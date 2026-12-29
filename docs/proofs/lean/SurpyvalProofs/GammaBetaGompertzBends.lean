import SurpyvalProofs.GammaBetaGompertzHeldTilt

/-!
# How fast the hazard of a Gamma moves

For Lemma 7 and Theorem 17 of `docs/proofs/gamma_beta_gompertz.rst`. `U` is a Gamma of the shape `k` and the rate 1, and `y = log ζ`. `dens k y = e^{k y - e^y}` is `Γ(k)` times the density of `log U` at `y`; `later` and `sooner` are its integrals beyond `y` and up to `y`.

* `late k y`, the page's `A` for a unit still running, and `left k y = A + k - ζ`, its `q`, the mean life left: `A' = A q` and `q' = A q - ζ`. `q` is between 1 and `k`, and goes one way.
* `soon k y`, the page's `A` for one found failed, and `gone k y = A + ζ - k`, its `q`: `A' = -A q` and `q' = ζ - A q`. `q` is between 0 and `ζ`, and rises.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzBends

variable {k y : ℝ}

noncomputable def dens (k y : ℝ) : ℝ := exp (k * y - exp y)
noncomputable def later (k y : ℝ) : ℝ := ∫ v in Ioi y, dens k v
noncomputable def sooner (k y : ℝ) : ℝ := ∫ v in Iic y, dens k v

lemma dens_pos (k y : ℝ) : 0 < dens k y := exp_pos _

lemma dens_int (hk : 0 < k) : Integrable (dens k) := (GammaBetaGompertzHeld.gamma_base.int k hk).congr (Eventually.of_forall fun y => by
  simp only [GammaBetaGompertzHeld.tilt, dens]; rw [← exp_add, sub_eq_add_neg])

lemma dens_slope (k y : ℝ) : HasDerivAt (dens k) (dens k y * (k - exp y)) y := by
  unfold dens
  exact ((((hasDerivAt_id y).const_mul k).sub (hasDerivAt_exp y)).exp).congr_deriv (by simp)

lemma dens_cont (k : ℝ) : Continuous (dens k) := by unfold dens; fun_prop

/-- `ζ` times the density is that of the next shape. -/
lemma dens_up (k y : ℝ) : exp y * dens k y = dens (k + 1) y := by unfold dens; rw [← exp_add]; congr 1; ring

lemma later_pos (hk : 0 < k) (y : ℝ) : 0 < later k y := by
  unfold later
  rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun v => (dens_pos k v).le) (dens_int hk).integrableOn]
  have : Function.support (dens k) ∩ Ioi y = Ioi y := inter_eq_right.2 fun v _ => (dens_pos k v).ne'
  rw [this]; simp

lemma sooner_pos (hk : 0 < k) (y : ℝ) : 0 < sooner k y := by
  unfold sooner
  rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun v => (dens_pos k v).le) (dens_int hk).integrableOn]
  have : Function.support (dens k) ∩ Iic y = Iic y := inter_eq_right.2 fun v _ => (dens_pos k v).ne'
  rw [this]; simp

lemma sooner_slope (hk : 0 < k) (y : ℝ) : HasDerivAt (sooner k) (dens k y) y := GeneralSpread.upTo_slope (dens_int hk) (dens_cont k).continuousAt

lemma total (hk : 0 < k) (y : ℝ) : sooner k y + later k y = ∫ v, dens k v := by
  unfold sooner later
  rw [← setIntegral_union (Iic_disjoint_Ioi le_rfl) measurableSet_Ioi (dens_int hk).integrableOn (dens_int hk).integrableOn, Iic_union_Ioi, setIntegral_univ]

lemma later_slope (hk : 0 < k) (y : ℝ) : HasDerivAt (later k) (-dens k y) y := by
  have e : later k = fun y => (∫ v, dens k v) - sooner k y := funext fun y => by linarith [total hk y]
  rw [e]; exact (sooner_slope hk y).const_sub _

lemma sooner_low (hk : 0 < k) : Tendsto (sooner k) atBot (𝓝 0) := GeneralSpread.upTo_low _ (dens_int hk)

lemma later_high (hk : 0 < k) : Tendsto (later k) atTop (𝓝 0) := by
  have e : later k = fun y => (∫ v, dens k v) - sooner k y := funext fun y => by linarith [total hk y]
  have l : Tendsto (sooner k) atTop (𝓝 (∫ v, dens k v)) := (aecover_Iic tendsto_id).integral_tendsto_of_countably_generated (dens_int hk)
  rw [e]; simpa using l.const_sub (∫ v, dens k v)

lemma dens_low (hk : 0 < k) : Tendsto (dens k) atBot (𝓝 0) := by
  have : Tendsto (fun y : ℝ => exp (k * y)) atBot (𝓝 0) := tendsto_exp_atBot.comp (tendsto_id.const_mul_atBot hk)
  exact squeeze_zero (fun y => (dens_pos k y).le) (fun y => exp_le_exp.2 (by linarith [exp_pos y])) this

lemma dens_high (k : ℝ) : Tendsto (dens k) atTop (𝓝 0) := by
  refine tendsto_exp_atBot.comp ?_
  have h : Tendsto (fun y : ℝ => y * (|k| - y / 2)) atTop atBot := by
    refine tendsto_id.atTop_mul_atBot₀ (tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_div_const (by norm_num))))
  refine tendsto_atBot_mono' _ ?_ h
  filter_upwards [eventually_ge_atTop 0] with y hy
  have := quadratic_le_exp_of_nonneg hy
  have := mul_le_mul_of_nonneg_right (le_abs_self k) hy
  nlinarith

/-- `ζ` times the chance beyond is at most the chance beyond of the next shape. -/
lemma later_up (hk : 0 < k) (y : ℝ) : exp y * later k y ≤ later (k + 1) y := by
  unfold later
  rw [← integral_const_mul]
  refine setIntegral_mono_on ((dens_int hk).integrableOn.const_mul _) (dens_int (by linarith)).integrableOn measurableSet_Ioi fun v hv => ?_
  rw [← dens_up]; exact mul_le_mul_of_nonneg_right (exp_le_exp.2 (le_of_lt hv)) (dens_pos k v).le

lemma later_high' (hk : 0 < k) : Tendsto (fun y => exp y * later k y) atTop (𝓝 0) :=
  squeeze_zero (fun y => (mul_pos (exp_pos y) (later_pos hk y)).le) (later_up hk) (later_high (by linarith))

/-! ## Signs from the slope and the limit -/

lemma from_top {f f' : ℝ → ℝ} (d : ∀ v, HasDerivAt f (f' v) v) (l : Tendsto f atTop (𝓝 0)) {y : ℝ} (s : ∀ v, y ≤ v → f' v ≤ 0) : 0 ≤ f y := by
  have anti : AntitoneOn f (Ici y) := antitoneOn_of_deriv_nonpos (convex_Ici y) (fun v _ => (d v).continuousAt.continuousWithinAt) (fun v _ => (d v).differentiableAt.differentiableWithinAt) fun v hv => by
    rw [interior_Ici] at hv; rw [(d v).deriv]; exact s v (le_of_lt hv)
  exact le_of_tendsto l (by filter_upwards [eventually_ge_atTop y] with v hv using anti (mem_Ici.2 le_rfl) hv hv)

lemma from_bot {f f' : ℝ → ℝ} (d : ∀ v, HasDerivAt f (f' v) v) (l : Tendsto f atBot (𝓝 0)) {y : ℝ} (s : ∀ v, v ≤ y → 0 ≤ f' v) : 0 ≤ f y := by
  have mono : MonotoneOn f (Iic y) := monotoneOn_of_deriv_nonneg (convex_Iic y) (fun v _ => (d v).continuousAt.continuousWithinAt) (fun v _ => (d v).differentiableAt.differentiableWithinAt) fun v hv => by
    rw [interior_Iic] at hv; rw [(d v).deriv]; exact s v (le_of_lt hv)
  exact le_of_tendsto l (by filter_upwards [eventually_le_atBot y] with v hv using mono hv (mem_Iic.2 le_rfl) hv)

/-! ## A unit still running -/

/-- The page's `A` and `q`. -/
noncomputable def late (k y : ℝ) : ℝ := dens k y / later k y
noncomputable def left (k y : ℝ) : ℝ := late k y + k - exp y

lemma late_pos (hk : 0 < k) (y : ℝ) : 0 < late k y := div_pos (dens_pos k y) (later_pos hk y)

lemma late_slope (hk : 0 < k) (y : ℝ) : HasDerivAt (late k) (late k y * left k y) y := by
  have p := (later_pos hk y).ne'
  refine ((dens_slope k y).div (later_slope hk y) p).congr_deriv ?_
  unfold left late; field_simp; ring

lemma left_slope (hk : 0 < k) (y : ℝ) : HasDerivAt (left k) (late k y * left k y - exp y) y := ((late_slope hk y).add_const k).sub (hasDerivAt_exp y)

/-- `h - ζ (chance beyond)`: not above 0 for a shape of 1 or more, not below 0 for one of at most 1. -/
lemma gap_sign (hk : 0 < k) (y : ℝ) : (1 ≤ k → dens k y ≤ exp y * later k y) ∧ (k ≤ 1 → exp y * later k y ≤ dens k y) := by
  -- both sides over `ζ` are integrals of `u^{k-1} e^{-u}`; the slope of the difference over `ζ`
  have d : ∀ v, HasDerivAt (fun v => later k v - dens k v * exp (-v)) (-(dens k v * exp (-v) * (k - 1))) v := fun v => by
    refine ((later_slope hk v).sub ((dens_slope k v).mul (hasDerivAt_neg v).exp)).congr_deriv ?_
    have : exp v * exp (-v) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
    linear_combination (dens k v) * this
  have l : Tendsto (fun v => later k v - dens k v * exp (-v)) atTop (𝓝 0) := by simpa using (later_high hk).sub ((dens_high k).mul tendsto_exp_neg_atTop_nhds_zero)
  have pos : ∀ v, 0 < dens k v * exp (-v) := fun v => mul_pos (dens_pos k v) (exp_pos _)
  have back : dens k y * exp (-y) * exp y = dens k y := by rw [mul_assoc, ← exp_add, neg_add_cancel, exp_zero, mul_one]
  constructor <;> intro h
  · have := from_top d l (y := y) fun v _ => by nlinarith [pos v]
    have := mul_nonneg this (exp_pos y).le
    nlinarith
  · have := from_top (fun v => (d v).neg) (by have := l.neg; rwa [neg_zero] at this) (y := y) fun v _ => by have := pos v; nlinarith
    simp only [Pi.neg_apply] at this
    have := mul_nonneg this (exp_pos y).le
    nlinarith

/-- The mean life left is between 1 and `k`. -/
lemma left_between (hk : 0 < k) (y : ℝ) : (1 ≤ k → 1 ≤ left k y ∧ left k y ≤ k) ∧ (k ≤ 1 → k ≤ left k y ∧ left k y ≤ 1) := by
  have p := later_pos hk y
  have d : ∀ v, HasDerivAt (fun v => dens k v - (exp v + 1 - k) * later k v) (dens k v - exp v * later k v) v := fun v => by
    refine ((dens_slope k v).sub ((((hasDerivAt_exp v).add_const 1).sub_const k).mul (later_slope hk v))).congr_deriv ?_
    ring
  have l : Tendsto (fun v => dens k v - (exp v + 1 - k) * later k v) atTop (𝓝 0) := by
    have := ((dens_high k).sub (later_high' hk)).sub ((later_high hk).const_mul (1 - k))
    simp only [sub_zero, mul_zero] at this
    exact this.congr fun v => by ring
  have one : ∀ {c : ℝ}, left k y - c = (dens k y - (exp y + c - k) * later k y) / later k y := fun {c} => by unfold left late; field_simp; ring
  constructor <;> intro h
  · refine ⟨?_, ?_⟩
    · have := from_top d l (y := y) fun v _ => by linarith [(gap_sign hk v).1 h]
      have := div_nonneg this p.le
      rw [← one] at this; linarith
    · have := div_nonpos_of_nonpos_of_nonneg (by linarith [(gap_sign hk y).1 h] : dens k y - (exp y + k - k) * later k y ≤ 0) p.le
      rw [← one] at this; linarith
  · refine ⟨?_, ?_⟩
    · have := div_nonneg (by linarith [(gap_sign hk y).2 h] : 0 ≤ dens k y - (exp y + k - k) * later k y) p.le
      rw [← one] at this; linarith
    · have := from_top (fun v => (d v).neg) (by have := l.neg; rwa [neg_zero] at this) (y := y) fun v _ => by linarith [(gap_sign hk v).2 h]
      simp only [Pi.neg_apply] at this
      have := div_nonpos_of_nonpos_of_nonneg (by linarith : dens k y - (exp y + 1 - k) * later k y ≤ 0) p.le
      rw [← one] at this; linarith

lemma left_pos (hk : 0 < k) (y : ℝ) : 0 < left k y := by
  rcases le_total 1 k with h | h
  · linarith [((left_between hk y).1 h).1]
  · linarith [((left_between hk y).2 h).1]

lemma left_le (hk : 0 < k) (y : ℝ) : left k y ≤ max k 1 := by
  rcases le_total 1 k with h | h
  · exact ((left_between hk y).1 h).2.trans (le_max_left _ _)
  · exact ((left_between hk y).2 h).2.trans (le_max_right _ _)

/-- The mean life left falls for a shape of 1 or more, and rises for one of at most 1. -/
lemma left_way (hk : 0 < k) (y : ℝ) : (1 ≤ k → late k y * left k y ≤ exp y) ∧ (k ≤ 1 → exp y ≤ late k y * left k y) := by
  -- the hazard `A / ζ` goes the other way
  have dz : ∀ v, HasDerivAt (fun v => late k v * exp (-v)) (late k v * exp (-v) * (left k v - 1)) v := fun v =>
    ((late_slope hk v).mul (hasDerivAt_neg v).exp).congr_deriv (by ring)
  set c := late k y * exp (-y) with hc
  have c0 : 0 < c := mul_pos (late_pos hk y) (exp_pos _)
  have back : c * exp y = late k y := by rw [hc, mul_assoc, ← exp_add, neg_add_cancel, exp_zero, mul_one]
  -- `R = q (chance beyond)` against `(chance beyond) / hazard`
  have d : ∀ v, HasDerivAt (fun v => c * (dens k v + (k - exp v) * later k v) - later k v) (exp v * later k v * (late k v * exp (-v) - c)) v := fun v => by
    refine ((((dens_slope k v).add (((hasDerivAt_exp v).const_sub k).mul (later_slope hk v))).const_mul c).sub (later_slope hk v)).congr_deriv ?_
    have e1 : exp v * exp (-v) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
    have e2 : later k v * late k v = dens k v := by unfold late; field_simp [(later_pos hk v).ne']
    linear_combination (-(later k v * late k v)) * e1 - e2
  have l : Tendsto (fun v => c * (dens k v + (k - exp v) * later k v) - later k v) atTop (𝓝 0) := by
    have := ((((dens_high k).add ((later_high hk).const_mul k)).sub (later_high' hk)).const_mul c).sub (later_high hk)
    simp only [mul_zero, add_zero, sub_zero] at this
    exact this.congr fun v => by ring
  have here : c * (dens k y + (k - exp y) * later k y) - later k y = later k y * exp (-y) * (late k y * left k y - exp y) := by
    have e1 : exp y * exp (-y) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
    have e2 : later k y * late k y = dens k y := by unfold late; field_simp [(later_pos hk y).ne']
    rw [hc]; unfold left
    linear_combination (-(late k y * exp (-y))) * e2 + later k y * e1
  have m : 0 < later k y * exp (-y) := mul_pos (later_pos hk y) (exp_pos _)
  constructor <;> intro h
  · have mono : Monotone fun v => late k v * exp (-v) := monotone_of_deriv_nonneg (fun v => (dz v).differentiableAt) fun v => by
      rw [(dz v).deriv]; exact mul_nonneg (mul_pos (late_pos hk v) (exp_pos _)).le (by linarith [((left_between hk v).1 h).1])
    have := from_top (fun v => (d v).neg) (by have := l.neg; rwa [neg_zero] at this) (y := y) fun v hv => by
      have := mono hv; simp only at this
      have p := mul_pos (exp_pos v) (later_pos hk v)
      have := mul_nonneg p.le (sub_nonneg.2 this)
      linarith
    simp only [Pi.neg_apply] at this
    rw [here] at this
    by_contra q
    have := mul_pos m (sub_pos.2 (not_le.1 q)); linarith
  · have anti : Antitone fun v => late k v * exp (-v) := antitone_of_deriv_nonpos (fun v => (dz v).differentiableAt) fun v => by
      rw [(dz v).deriv]; exact mul_nonpos_of_nonneg_of_nonpos (mul_pos (late_pos hk v) (exp_pos _)).le (by linarith [((left_between hk v).2 h).2])
    have := from_top d l (y := y) fun v hv => by
      have := anti hv; simp only at this
      exact mul_nonpos_of_nonneg_of_nonpos (mul_pos (exp_pos v) (later_pos hk v)).le (by linarith)
    rw [here] at this
    by_contra q
    have := mul_neg_of_pos_of_neg m (sub_neg.2 (not_le.1 q)); linarith

/-! ## A unit found failed -/

noncomputable def soon (k y : ℝ) : ℝ := dens k y / sooner k y
noncomputable def gone (k y : ℝ) : ℝ := soon k y + exp y - k

lemma soon_pos (hk : 0 < k) (y : ℝ) : 0 < soon k y := div_pos (dens_pos k y) (sooner_pos hk y)

lemma soon_slope (hk : 0 < k) (y : ℝ) : HasDerivAt (soon k) (-(soon k y * gone k y)) y := by
  have p := (sooner_pos hk y).ne'
  refine ((dens_slope k y).div (sooner_slope hk y) p).congr_deriv ?_
  unfold gone soon; field_simp; ring

lemma gone_slope (hk : 0 < k) (y : ℝ) : HasDerivAt (gone k) (exp y - soon k y * gone k y) y :=
  (((soon_slope hk y).add (hasDerivAt_exp y)).sub_const k).congr_deriv (by ring)

/-- `ζ` times the chance up to `ζ` goes to 0 at the start. -/
lemma sooner_low' (hk : 0 < k) : Tendsto (fun y => exp y * sooner k y) atBot (𝓝 0) := by simpa using tendsto_exp_atBot.mul (sooner_low hk)

/-- `E(ζ - U | U < ζ)` is between 0 and `ζ`. -/
lemma gone_between (hk : 0 < k) (y : ℝ) : 0 < gone k y ∧ gone k y ≤ exp y := by
  have p := sooner_pos hk y
  have d : ∀ v, HasDerivAt (fun v => dens k v + (exp v - k) * sooner k v) (exp v * sooner k v) v := fun v =>
    ((dens_slope k v).add (((hasDerivAt_exp v).sub_const k).mul (sooner_slope hk v))).congr_deriv (by ring)
  have l : Tendsto (fun v => dens k v + (exp v - k) * sooner k v) atBot (𝓝 0) := by
    have := ((dens_low hk).add (sooner_low' hk)).sub ((sooner_low hk).const_mul k)
    simp only [add_zero, mul_zero, sub_zero] at this
    exact this.congr fun v => by ring
  have d2 : ∀ v, HasDerivAt (fun v => k * sooner k v - dens k v) (exp v * dens k v) v := fun v =>
    (((sooner_slope hk v).const_mul k).sub (dens_slope k v)).congr_deriv (by ring)
  have l2 : Tendsto (fun v => k * sooner k v - dens k v) atBot (𝓝 0) := by simpa using ((sooner_low hk).const_mul k).sub (dens_low hk)
  have e : gone k y = (dens k y + (exp y - k) * sooner k y) / sooner k y := by unfold gone soon; field_simp; ring
  have e2 : exp y - gone k y = (k * sooner k y - dens k y) / sooner k y := by unfold gone soon; field_simp; ring
  constructor
  · rw [e]
    refine div_pos ?_ p
    have low := from_bot d l (y := y - 1) fun v _ => (mul_pos (exp_pos v) (sooner_pos hk v)).le
    have mono : StrictMono fun v => dens k v + (exp v - k) * sooner k v := strictMono_of_deriv_pos fun v => by rw [(d v).deriv]; exact mul_pos (exp_pos v) (sooner_pos hk v)
    exact low.trans_lt (mono (by linarith : y - 1 < y))
  · have := div_nonneg (from_bot d2 l2 (y := y) fun v _ => (mul_pos (exp_pos v) (dens_pos k v)).le) p.le
    rw [← e2] at this; linarith

/-- And it rises. -/
lemma gone_way (hk : 0 < k) (y : ℝ) : soon k y * gone k y ≤ exp y := by
  have dz : ∀ v, HasDerivAt (fun v => soon k v * exp (-v)) (-(soon k v * exp (-v) * (gone k v + 1))) v := fun v =>
    ((soon_slope hk v).mul (hasDerivAt_neg v).exp).congr_deriv (by ring)
  set c := soon k y * exp (-y) with hc
  have d : ∀ v, HasDerivAt (fun v => sooner k v - c * (dens k v + (exp v - k) * sooner k v)) (exp v * sooner k v * (soon k v * exp (-v) - c)) v := fun v => by
    refine ((sooner_slope hk v).sub (((dens_slope k v).add (((hasDerivAt_exp v).sub_const k).mul (sooner_slope hk v))).const_mul c)).congr_deriv ?_
    have e1 : exp v * exp (-v) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
    have e2 : sooner k v * soon k v = dens k v := by unfold soon; field_simp [(sooner_pos hk v).ne']
    linear_combination (-(sooner k v * soon k v)) * e1 - e2
  have l : Tendsto (fun v => sooner k v - c * (dens k v + (exp v - k) * sooner k v)) atBot (𝓝 0) := by
    have := (sooner_low hk).sub ((((dens_low hk).add (sooner_low' hk)).sub ((sooner_low hk).const_mul k)).const_mul c)
    simp only [add_zero, mul_zero, sub_zero] at this
    exact this.congr fun v => by ring
  have here : sooner k y - c * (dens k y + (exp y - k) * sooner k y) = sooner k y * exp (-y) * (exp y - soon k y * gone k y) := by
    have e1 : exp y * exp (-y) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
    have e2 : sooner k y * soon k y = dens k y := by unfold soon; field_simp [(sooner_pos hk y).ne']
    rw [hc]; unfold gone
    linear_combination (soon k y * exp (-y)) * e2 - sooner k y * e1
  have anti : Antitone fun v => soon k v * exp (-v) := antitone_of_deriv_nonpos (fun v => (dz v).differentiableAt) fun v => by
    rw [(dz v).deriv]; have := mul_nonneg (mul_pos (soon_pos hk v) (exp_pos (-v))).le (by linarith [(gone_between hk v).1] : 0 ≤ gone k v + 1); linarith
  have := from_bot d l (y := y) fun v hv => by
    have := anti hv; simp only at this
    exact mul_nonneg (mul_pos (exp_pos v) (sooner_pos hk v)).le (by linarith)
  rw [here] at this
  have m : 0 < sooner k y * exp (-y) := mul_pos (sooner_pos hk y) (exp_pos _)
  by_contra q
  have := mul_neg_of_pos_of_neg m (sub_neg.2 (not_le.1 q)); linarith

end Surpyval.GammaBetaGompertzBends
