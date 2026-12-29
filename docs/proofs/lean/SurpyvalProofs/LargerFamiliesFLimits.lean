import SurpyvalProofs.LargerFamiliesFLaws
import SurpyvalProofs.LargerFamiliesMeans
import SurpyvalProofs.LargerFamiliesGammaCeiling

/-!
The limit laws of the GeneralizedF, of larger_families.rst: every GeneralizedGamma, the power laws that stop at an age, the Pareto laws that begin at one, and
the laws with two exponential tails; and with them **Theorems 1, 2 and 3** for it.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesTypes Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesF
open Surpyval.LargerFamiliesFLaws Surpyval.LargerFamiliesDensity Surpyval.LargerFamiliesGammaLimits Surpyval.LargerFamiliesLimits
open Surpyval.LargerFamiliesOneSided

namespace Surpyval.LargerFamiliesFLimits

/-! ## Where the bells tend to -/

/-- `log (1 + p y) / p`, with `y` in its place at `p = 0`. -/
noncomputable def soft (p y : ℝ) : ℝ := if p = 0 then y else log (1 + p * y) / p

lemma soft_bounds {p y : ℝ} (hp : 0 < p) (h : 0 < 1 + p * y) : y / (1 + p * y) ≤ log (1 + p * y) / p ∧ log (1 + p * y) / p ≤ y := by
  constructor
  · have := one_sub_inv_le_log_of_pos h
    rw [le_div_iff₀ hp]
    have e : y / (1 + p * y) * p = 1 - (1 + p * y)⁻¹ := by
      have := h.ne'
      rw [eq_sub_iff_add_eq, div_mul_eq_mul_div, inv_eq_one_div, ← add_div, div_eq_one_iff_eq this]; ring
    rw [e]; exact this
  · rw [div_le_iff₀ hp]; have := log_le_sub_one_of_pos h; linarith

lemma soft_tendsto {ps ys : ℕ → ℝ} {p y : ℝ} (hps : ∀ n, 0 < ps n) (hp : Tendsto ps atTop (𝓝 p)) (hy : Tendsto ys atTop (𝓝 y)) (h : 0 < 1 + p * y) :
    Tendsto (fun n => log (1 + ps n * ys n) / ps n) atTop (𝓝 (soft p y)) := by
  have hm : Tendsto (fun n => 1 + ps n * ys n) atTop (𝓝 (1 + p * y)) := (hp.mul hy).const_add 1
  rcases eq_or_ne p 0 with rfl | h0
  · rw [soft, ite_eq_left rfl]
    have ev := hm.eventually (lt_mem_nhds h)
    have low : Tendsto (fun n => ys n / (1 + ps n * ys n)) atTop (𝓝 y) := by
      have := hy.div hm h.ne'
      rw [zero_mul, add_zero, div_one] at this; exact this
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' low hy (ev.mono fun n hn => (soft_bounds (hps n) hn).1) (ev.mono fun n hn => (soft_bounds (hps n) hn).2)
  · rw [soft, ite_eq_right h0]; exact (hm.log h.ne').div hp h0

/-- The first shape keeps a size: a member, or (`p = 0`) a GeneralizedGamma's bell. -/
lemma hb_steady {as ps ts : ℕ → ℝ} {a p t : ℝ} (hps : ∀ n, 0 < ps n) (ha : Tendsto as atTop (𝓝 a)) (hp : Tendsto ps atTop (𝓝 p)) (hp0 : 0 ≤ p)
    (hp1 : p < 1) (ht : Tendsto ts atTop (𝓝 t)) : Tendsto (fun n => hb (as n) (ps n) (ts n)) atTop (𝓝 (a * (t - soft p (exp t - 1)))) := by
  have h : 0 < 1 + p * (exp t - 1) := by
    have : 1 + p * (exp t - 1) = (1 - p) + p * exp t := by ring
    rw [this]; exact add_pos_of_pos_of_nonneg (by linarith) (mul_nonneg hp0 (exp_pos t).le)
  exact ha.mul (ht.sub (soft_tendsto hps hp (((continuous_exp.tendsto t).comp ht).sub_const 1) h))

/-- A function with the value and the slope 0 at 0 and a second derivative that is not below 0 is not below 0. -/
lemma nonneg_of_bend {f f' f'' : ℝ → ℝ} {d : ℝ} (h1 : ∀ t ∈ Icc (-d) d, HasDerivAt f (f' t) t) (h2 : ∀ t ∈ Icc (-d) d, HasDerivAt f' (f'' t) t)
    (h3 : ∀ t ∈ Icc (-d) d, 0 ≤ f'' t) (h0 : f 0 = 0) (h0' : f' 0 = 0) {t : ℝ} (ht : t ∈ Icc (-d) d) : 0 ≤ f t := by
  have hd : 0 ≤ d := by linarith [ht.1, ht.2]
  have m0 : (0 : ℝ) ∈ Icc (-d) d := ⟨by linarith, hd⟩
  have conv : ConvexOn ℝ (Icc (-d) d) f := convexOn_of_hasDerivWithinAt2_nonneg (convex_Icc _ _) (fun t ht => (h1 t ht).continuousAt.continuousWithinAt)
    (fun t ht => (h1 t (interior_subset ht)).hasDerivWithinAt) (fun t ht => (h2 t (interior_subset ht)).hasDerivWithinAt) fun t ht => h3 t (interior_subset ht)
  have hd0 := h1 0 m0
  rw [h0'] at hd0
  rcases lt_trichotomy t 0 with h | h | h
  · have := conv.slope_le_of_hasDerivAt ht m0 h hd0
    rw [slope_def_field, h0, div_nonpos_iff] at this
    rcases this with ⟨a, b⟩ | ⟨a, b⟩ <;> linarith
  · rw [h, h0]
  · have := conv.le_slope_of_hasDerivAt m0 ht h hd0
    rw [slope_def_field, h0, sub_zero, sub_zero] at this
    by_contra! hc
    exact absurd (div_neg_of_neg_of_pos hc h) (not_lt.2 this)

/-- Next to the peak it is as the square, to a share `e^{3 d} - 1` within `d` of it. -/
lemma hb_square {a p : ℝ} (ha : 0 < a) (hp : 0 < p) (hp1 : p < 1) {d t : ℝ} (ht : t ∈ Icc (-d) d) :
    a * (1 - p) * exp (-(3 * d)) * t ^ 2 / 2 ≤ -hb a p t ∧ -hb a p t ≤ a * (1 - p) * exp (3 * d) * t ^ 2 / 2 := by
  have hq : 0 < 1 - p := by linarith
  let W : ℝ → ℝ := fun t => 1 + p * (exp t - 1)
  have hW : ∀ t, 0 < W t := arg_pos hp hp1
  have dW : ∀ t, HasDerivAt W (p * exp t) t := fun t => (((hasDerivAt_exp t).sub_const 1).const_mul p).const_add 1
  have d1 : ∀ t, HasDerivAt (fun t => -hb a p t) (a * (exp t / W t - 1)) t := fun t => by
    refine ((((hasDerivAt_id t).sub (((dW t).log (hW t).ne').div_const p)).const_mul a).neg).congr_deriv ?_
    have := (hW t).ne'
    field_simp; ring
  have d2 : ∀ t, HasDerivAt (fun t => a * (exp t / W t - 1)) (a * (1 - p) * (exp t / W t ^ 2)) t := fun t => by
    refine ((((hasDerivAt_exp t).div (dW t) (hW t).ne').sub_const 1).const_mul a).congr_deriv ?_
    have := (hW t).ne'
    have e : exp t * W t - exp t * (p * exp t) = (1 - p) * exp t := by simp only [W]; ring
    rw [e]; field_simp
  -- the factor is between `e^{-3 d}` and `e^{3 d}`
  have fac : ∀ t ∈ Icc (-d) d, exp (-(3 * d)) ≤ exp t / W t ^ 2 ∧ exp t / W t ^ 2 ≤ exp (3 * d) := by
    intro t ht
    have hd : 0 ≤ d := by linarith [ht.1, ht.2]
    have e0 : W t = (1 - p) * 1 + p * exp t := by simp only [W]; ring
    have x1 : exp (-d) ≤ exp t := exp_le_exp.2 ht.1
    have x2 : exp t ≤ exp d := exp_le_exp.2 ht.2
    have x3 : exp (-d) ≤ 1 := exp_le_one_iff.2 (by linarith)
    have x4 : 1 ≤ exp d := one_le_exp hd
    have w1 : exp (-d) ≤ W t := by rw [e0]; nlinarith
    have w2 : W t ≤ exp d := by rw [e0]; nlinarith
    have s1 : W t ^ 2 ≤ exp (2 * d) := by
      have := pow_le_pow_left₀ (hW t).le w2 2
      rwa [← exp_nat_mul, show ((2 : ℕ) : ℝ) * d = 2 * d by norm_num] at this
    have s2 : exp (-(2 * d)) ≤ W t ^ 2 := by
      have := pow_le_pow_left₀ (exp_pos _).le w1 2
      rwa [← exp_nat_mul, show ((2 : ℕ) : ℝ) * -d = -(2 * d) by push_cast; ring] at this
    have p2 : 0 < W t ^ 2 := pow_pos (hW t) 2
    constructor
    · rw [le_div_iff₀ p2]
      calc exp (-(3 * d)) * W t ^ 2 ≤ exp (-(3 * d)) * exp (2 * d) := mul_le_mul_of_nonneg_left s1 (exp_pos _).le
        _ = exp (-d) := by rw [← exp_add]; congr 1; ring
        _ ≤ _ := x1
    · rw [div_le_iff₀ p2]
      calc exp t ≤ exp d := x2
        _ = exp (3 * d) * exp (-(2 * d)) := by rw [← exp_add]; congr 1; ring
        _ ≤ _ := mul_le_mul_of_nonneg_left s2 (exp_pos _).le
  have W0 : W 0 = 1 := by simp [W]
  have sq : ∀ c t : ℝ, HasDerivAt (fun t => c * t ^ 2 / 2) (c * t) t := fun c t =>
    (((hasDerivAt_pow 2 t).const_mul c).div_const 2).congr_deriv (by push_cast; ring)
  have ln : ∀ c t : ℝ, HasDerivAt (fun t => c * t) c t := fun c t => by simpa using (hasDerivAt_id t).const_mul c
  have aq : 0 < a * (1 - p) := mul_pos ha hq
  constructor
  · have := nonneg_of_bend (f := fun t => -hb a p t - a * (1 - p) * exp (-(3 * d)) * t ^ 2 / 2) (fun t _ => (d1 t).sub (sq _ t)) (fun t _ => (d2 t).sub (ln _ t))
      (fun t ht => by have := mul_le_mul_of_nonneg_left (fac t ht).1 aq.le; linarith) (by simp [hb_zero]) (by simp [W0]) ht
    linarith
  · have := nonneg_of_bend (f := fun t => a * (1 - p) * exp (3 * d) * t ^ 2 / 2 - -hb a p t) (fun t _ => (sq _ t).sub (d1 t)) (fun t _ => (ln _ t).sub (d2 t))
      (fun t ht => by have := mul_le_mul_of_nonneg_left (fac t ht).2 aq.le; linarith) (by simp [hb_zero]) (by simp [W0]) ht
    linarith

/-- The first shape runs off, `p ≤ 1/2`: the Normal's bell on the scale `1 / √(s₁ (1 - p))`. -/
lemma hb_normal {as ps ws : ℕ → ℝ} {w : ℝ} (has : ∀ n, 0 < as n) (hps : ∀ n, 0 < ps n) (hps2 : ∀ n, ps n ≤ 1 / 2) (ha : Tendsto as atTop atTop)
    (hw : Tendsto ws atTop (𝓝 w)) : Tendsto (fun n => hb (as n) (ps n) (1 / √(as n * (1 - ps n)) * ws n)) atTop (𝓝 (-w ^ 2 / 2)) := by
  set v : ℕ → ℝ := fun n => as n * (1 - ps n) with hv
  have v0 : ∀ n, 0 < v n := fun n => mul_pos (has n) (by linarith [hps2 n])
  have vt : Tendsto v atTop atTop := by
    refine tendsto_atTop_mono (fun n => ?_) (ha.atTop_div_const two_pos)
    have := has n; have := hps2 n; simp only [hv]; nlinarith
  have lt : Tendsto (fun n => 1 / √(v n)) atTop (𝓝 0) := by
    have : Tendsto (fun n => √(v n)) atTop atTop := tendsto_sqrt_atTop.comp vt
    simpa [Function.comp_def] using tendsto_inv_atTop_zero.comp this
  set d : ℕ → ℝ := fun n => |1 / √(v n) * ws n| with hd
  have dt : Tendsto d atTop (𝓝 0) := by
    have := (lt.mul hw).abs
    rw [zero_mul, abs_zero] at this; exact this
  have key : ∀ n, ws n ^ 2 * exp (-(3 * d n)) / 2 ≤ -hb (as n) (ps n) (1 / √(v n) * ws n) ∧
      -hb (as n) (ps n) (1 / √(v n) * ws n) ≤ ws n ^ 2 * exp (3 * d n) / 2 := fun n => by
    have h := hb_square (has n) (hps n) (by linarith [hps2 n]) (d := d n) (t := 1 / √(v n) * ws n) ⟨neg_abs_le _, le_abs_self _⟩
    have e : ∀ x : ℝ, as n * (1 - ps n) * x * (1 / √(v n) * ws n) ^ 2 / 2 = ws n ^ 2 * x / 2 := fun x => by
      have h2 : √(v n) ^ 2 = v n := sq_sqrt (v0 n).le
      have h3 := (v0 n).ne'
      rw [mul_pow, div_pow, one_pow, h2]
      show v n * x * (1 / v n * ws n ^ 2) / 2 = _
      field_simp
    rwa [e, e] at h
  have l1 : Tendsto (fun n => ws n ^ 2 * exp (-(3 * d n)) / 2) atTop (𝓝 (w ^ 2 / 2)) := by
    have := ((hw.pow 2).mul ((continuous_exp.tendsto _).comp ((dt.const_mul 3).neg))).div_const 2
    simpa using this
  have l2 : Tendsto (fun n => ws n ^ 2 * exp (3 * d n) / 2) atTop (𝓝 (w ^ 2 / 2)) := by
    have := ((hw.pow 2).mul ((continuous_exp.tendsto _).comp (dt.const_mul 3))).div_const 2
    simpa using this
  have := (tendsto_of_tendsto_of_tendsto_of_le_of_le l1 l2 (fun n => (key n).1) fun n => (key n).2).neg
  refine (this.congr fun n => neg_neg _).trans (le_of_eq ?_)
  congr 1; ring

/-- The first shape falls to 0 and `p` to 0 with it: the power law's, off 0. -/
lemma hb_power {as ps ws : ℕ → ℝ} {w : ℝ} (has : ∀ n, 0 < as n) (hps : ∀ n, 0 < ps n) (hps2 : ∀ n, ps n ≤ 1 / 2) (ha : Tendsto as atTop (𝓝 0))
    (hp : Tendsto ps atTop (𝓝 0)) (hw : Tendsto ws atTop (𝓝 w)) (hw0 : w ≠ 0) :
    Tendsto (fun n => exp (hb (as n) (ps n) (1 / as n * ws n))) atTop (𝓝 (powerD w)) := by
  have form : ∀ n, hb (as n) (ps n) (1 / as n * ws n) = ws n - as n * (log (1 + ps n * (exp (1 / as n * ws n) - 1)) / ps n) := fun n => by
    have := (has n).ne'; simp only [hb]; field_simp
  simp only [form]
  rcases lt_or_gt_of_ne hw0 with h | h
  · -- before 0: what is taken off is at most `2 s₁`
    have : powerD w = exp (w - 0) := by rw [powerD, ite_eq_left h.le, sub_zero]
    rw [this]
    refine (continuous_exp.tendsto _).comp (hw.sub ?_)
    have a2 : Tendsto (fun n => 2 * as n) atTop (𝓝 0) := by simpa using ha.const_mul 2
    refine squeeze_zero_norm' ?_ a2
    filter_upwards [hw.eventually_lt_const h] with n hn
    set y := exp (1 / as n * ws n) - 1 with hy
    have y1 : y ≤ 0 := by
      have := exp_le_one_iff.2 (show 1 / as n * ws n ≤ 0 from mul_nonpos_of_nonneg_of_nonpos (by have := has n; positivity) hn.le); linarith
    have y2 : -1 ≤ y := by have := exp_pos (1 / as n * ws n); linarith
    have p0 := hps n
    have p2 := hps2 n
    have g : 1 / 2 ≤ 1 + ps n * y := by nlinarith
    obtain ⟨b1, b2⟩ := soft_bounds p0 (show 0 < 1 + ps n * y by linarith)
    have b3 : -2 ≤ y / (1 + ps n * y) := by rw [le_div_iff₀ (by linarith)]; nlinarith
    rw [Real.norm_eq_abs, abs_mul, abs_of_pos (has n), mul_comm 2]
    refine mul_le_mul_of_nonneg_left ?_ (has n).le
    rw [abs_le]; constructor <;> linarith
  · -- past 0 it runs off to minus infinity
    have : powerD w = 0 := ite_eq_right (not_le.2 h)
    rw [this]
    refine tendsto_exp_atBot.comp ?_
    refine tendsto_atBot.2 fun B => ?_
    -- a fixed `p₀` with `w - w / p₀` far enough down
    obtain ⟨p₀, h0, h1, h2⟩ : ∃ p₀ : ℝ, 0 < p₀ ∧ p₀ ≤ 1 / 2 ∧ w - w / p₀ < B - 1 := by
      have hz : 0 < w / (|w| + |B| + 2 + 2 * w) := by have := abs_nonneg B; have := abs_nonneg w; positivity
      refine ⟨w / (|w| + |B| + 2 + 2 * w), hz, ?_, ?_⟩
      · rw [div_le_iff₀ (by have := abs_nonneg B; have := abs_nonneg w; positivity)]
        linarith [abs_nonneg B, abs_nonneg w]
      · have : w / (w / (|w| + |B| + 2 + 2 * w)) = |w| + |B| + 2 + 2 * w := by field_simp
        rw [this]; linarith [neg_abs_le B, abs_nonneg w]
    have lim : Tendsto (fun n => ws n - (ws n + as n * log p₀) / p₀) atTop (𝓝 (w - (w + 0 * log p₀) / p₀)) :=
      hw.sub ((hw.add (ha.mul_const _)).div_const _)
    rw [zero_mul, add_zero] at lim
    filter_upwards [lim.eventually_lt_const (show w - w / p₀ < B by linarith), hw.eventually_const_lt h, hp.eventually_lt_const h0] with n hn hn0 hnp
    refine le_trans ?_ hn.le
    have a0 := has n
    set x := 1 / as n * ws n with hx
    have x0 : 0 ≤ x := by positivity
    have y0 : 0 ≤ exp x - 1 := by linarith [one_le_exp x0]
    -- the log grows by less than in proportion
    have mono : log (1 + p₀ * (exp x - 1)) / p₀ ≤ log (1 + ps n * (exp x - 1)) / ps n := by
      have hs : 0 ≤ ps n / p₀ := div_nonneg (hps n).le h0.le
      have hs1 : ps n / p₀ ≤ 1 := (div_le_one h0).2 hnp.le
      have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (show 0 < 1 + p₀ * (exp x - 1) by positivity)) (mem_Ioi.2 (zero_lt_one' ℝ)) hs (sub_nonneg.2 hs1)
        (by ring)
      simp only [smul_eq_mul, log_one, mul_zero, add_zero] at this
      have e : ps n / p₀ * (1 + p₀ * (exp x - 1)) + (1 - ps n / p₀) * 1 = 1 + ps n * (exp x - 1) := by field_simp; ring
      rw [e] at this
      rw [le_div_iff₀ (hps n)]
      refine le_trans (le_of_eq ?_) this
      field_simp
    have low : x + log p₀ ≤ log (1 + p₀ * (exp x - 1)) := by
      rw [le_log_iff_exp_le (by positivity), exp_add, exp_log h0]
      nlinarith
    have h3 := (div_le_div_of_nonneg_right low h0.le).trans mono
    have h4 := mul_le_mul_of_nonneg_left h3 a0.le
    have e : as n * ((x + log p₀) / p₀) = (ws n + as n * log p₀) / p₀ := by rw [hx]; field_simp
    rw [e] at h4
    linarith

/-- The first shape falls to 0 and `p` does not: two tails. -/
lemma hb_twoTails {as ps ws : ℕ → ℝ} {p w : ℝ} (has : ∀ n, 0 < as n) (hps : ∀ n, 0 < ps n) (hps2 : ∀ n, ps n ≤ 1 / 2) (ha : Tendsto as atTop (𝓝 0))
    (hp : Tendsto ps atTop (𝓝 p)) (hp0 : 0 < p) (hw : Tendsto ws atTop (𝓝 w)) :
    Tendsto (fun n => hb (as n) (ps n) (1 / as n * ws n)) atTop (𝓝 (w - max w 0 / p)) := by
  have key : ∀ n, ws n - max (ws n) 0 / ps n ≤ hb (as n) (ps n) (1 / as n * ws n) ∧
      hb (as n) (ps n) (1 / as n * ws n) ≤ ws n - (max (ws n) 0 + as n * log (ps n)) / ps n := by
    intro n
    have a0 := has n
    have p0 := hps n
    have p2 := hps2 n
    set x := 1 / as n * ws n with hx
    have form : hb (as n) (ps n) x = ws n - as n * log (1 + ps n * (exp x - 1)) / ps n := by simp only [hb, hx]; field_simp
    have hm : as n * max x 0 = max (ws n) 0 := by rw [mul_max_of_nonneg _ _ a0.le, mul_zero, hx]; congr 1; field_simp
    have W := arg_pos p0 (show ps n < 1 by linarith) x
    have x1 : exp x ≤ exp (max x 0) := exp_le_exp.2 (le_max_left _ _)
    have x2 : 1 ≤ exp (max x 0) := one_le_exp (le_max_right _ _)
    have up : log (1 + ps n * (exp x - 1)) ≤ max x 0 := by rw [log_le_iff_le_exp W]; nlinarith
    have low : max x 0 + log (ps n) ≤ log (1 + ps n * (exp x - 1)) := by
      rw [le_log_iff_exp_le W, exp_add, exp_log p0]
      rcases le_total x 0 with h | h
      · rw [max_eq_right h, exp_zero]; have := mul_pos p0 (exp_pos x); linarith
      · rw [max_eq_left h]; nlinarith
    rw [form]
    constructor
    · refine sub_le_sub_left (div_le_div_of_nonneg_right ?_ p0.le) _
      rw [← hm]; exact mul_le_mul_of_nonneg_left up a0.le
    · refine sub_le_sub_left (div_le_div_of_nonneg_right ?_ p0.le) _
      rw [← hm, ← mul_add]; exact mul_le_mul_of_nonneg_left low a0.le
  have m : Tendsto (fun n => max (ws n) 0) atTop (𝓝 (max w 0)) := hw.max tendsto_const_nhds
  have l1 := hw.sub (m.div hp hp0.ne')
  have l2 := hw.sub ((m.add (ha.mul (hp.log hp0.ne'))).div hp hp0.ne')
  rw [zero_mul, add_zero] at l2
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le l1 l2 (fun n => (key n).1) fun n => (key n).2

end Surpyval.LargerFamiliesFLimits
