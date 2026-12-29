import SurpyvalProofs.GrowthInflectionModel

/-!
# `InflectionS`: steep curves, the share that an event has of its own stretch

For part 1 of Theorem 11 of `docs/proofs/growth.rst` (`GrowthInflectionBeyond.lean`). `P` is at most the sum of the logs of the shares (`profile_le_shares`). A curve with `ψ > 0` is a multiple of `peakAt b ν`, with its peak at `ν = log ψ / b`, which is between `e^(-b |t - ν|)` and four times that. `clip a e ν` is the page's `ν'`, the point of the stretch nearest to `ν`, and `off l r (clip a e ν)` its distance `d` from the event; `ci` is the page's `c_i`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionShares

open GrowthRates GrowthInflectionCurve GrowthInflectionModel GrowthNear

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-! ## Shares of what an event's own stretch expects -/

/-- `P` is at most the sum of the logs of the shares of each event's own stretch. -/
lemma profile_le_shares (h : D.Legal) {g : ℝ → ℝ} (hg : D.Finite g) (hj : ∀ j, 0 < ∫ t in (D.a j)..(D.e j), g t) (o : ι → σ) (ok : κ → σ) {u : ι → ℝ} {v : κ → ℝ}
    (hu : ∀ i, log (g (D.x i) / ∫ t in (D.a (o i))..(D.e (o i)), g t) ≤ u i) (hv : ∀ k, log ((∫ t in (D.l k)..(D.r k), g t) / ∫ t in (D.a (ok k))..(D.e (ok k)), g t) ≤ v k) :
    profile D g ≤ ∑ i, D.w i * u i + ∑ k, D.n k * v k := by
  have le : ∀ j, log (∫ t in (D.a j)..(D.e j), g t) ≤ log (D.G g) := fun j => log_le_log (hj j) (by
    unfold History.G; exact Finset.single_le_sum (f := fun j => ∫ t in (D.a j)..(D.e j), g t) (fun j _ => (hj j).le) (Finset.mem_univ j))
  have a : ∀ i, D.w i * log (g (D.x i)) - D.w i * log (D.G g) ≤ D.w i * u i := fun i => by
    have := hu i
    rw [log_div (hg.at_x i).ne' (hj _).ne'] at this
    rw [← mul_sub]; exact mul_le_mul_of_nonneg_left (by linarith [le (o i)]) (h.w_pos i).le
  have b : ∀ k, D.n k * log (∫ t in (D.l k)..(D.r k), g t) - D.n k * log (D.G g) ≤ D.n k * v k := fun k => by
    have := hv k
    rw [log_div (hg.over_k k).ne' (hj _).ne'] at this
    rw [← mul_sub]; exact mul_le_mul_of_nonneg_left (by linarith [le (ok k)]) (h.n_pos k).le
  have s1 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => a i
  have s2 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => b k
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul] at s1 s2
  unfold profile History.N; linarith

/-- The point of the stretch from `a` to `e` that is nearest to `ν`. -/
noncomputable def clip (a e ν : ℝ) : ℝ := max a (min ν e)

/-- How far the event from `l` to `r` is from `y`. -/
noncomputable def off (l r y : ℝ) : ℝ := max 0 (max (l - y) (y - r))

lemma clip_mem {a e : ℝ} (h : a ≤ e) (ν : ℝ) : clip a e ν ∈ Icc a e := ⟨le_max_left _ _, max_le h (min_le_right _ _)⟩

lemma clip_dist {a e ν t : ℝ} (ht : t ∈ Icc a e) : |t - ν| = |t - clip a e ν| + |clip a e ν - ν| := by
  unfold clip
  rcases le_total ν e with l | l
  · rw [min_eq_left l]
    rcases le_total a ν with m | m
    · rw [max_eq_right m]; simp
    · rw [max_eq_left m, abs_of_nonneg (by linarith [ht.1]), abs_of_nonneg (by linarith [ht.1]), abs_of_nonneg (by linarith)]; ring
  · rw [min_eq_right l, max_eq_right (ht.1.trans ht.2), abs_of_nonpos (by linarith [ht.2]), abs_of_nonpos (by linarith [ht.2]), abs_of_nonpos (by linarith)]; ring

lemma clip_early {a e ν : ℝ} (h : ν ≤ a) : clip a e ν = a := max_eq_left ((min_le_left _ _).trans h)

/-- The page's `c_i(b)`, for an event from `l` on in a stretch of the width `w`. -/
noncomputable def ci (b l w : ℝ) : ℝ := max 4 (1 / (1 - exp (-(b * l)))) / (1 - exp (-(b * w / 2)))

lemma gone {b l : ℝ} (hb : 0 < b) (hl : 0 < l) : 0 < 1 - exp (-(b * l)) := by
  have : exp (-(b * l)) < 1 := Real.exp_lt_one_iff.2 (by have := mul_pos hb hl; linarith)
  linarith

lemma gone' {b w : ℝ} (hb : 0 < b) (hw : 0 < w) : 0 < 1 - exp (-(b * w / 2)) := by
  have := gone hb (half_pos hw); rwa [show b * (w / 2) = b * w / 2 by ring] at this

lemma ci_pos {b l w : ℝ} (hb : 0 < b) (hw : 0 < w) : 0 < ci b l w := div_pos (lt_max_of_lt_left (by norm_num)) (gone' hb hw)

lemma ci_big {b l w : ℝ} (hb : 0 < b) (hw : 0 < w) : 1 ≤ ci b l w := by
  unfold ci; rw [le_div_iff₀ (gone' hb hw)]
  have := exp_pos (-(b * w / 2)); have := le_max_left (4:ℝ) (1 / (1 - exp (-(b * l)))); linarith

/-! ## `ψ > 0`: a peak at `ν` -/

/-- The curve with the peak at `ν`, 1 there. -/
noncomputable def peakAt (b ν t : ℝ) : ℝ := 4 / (exp (b * (t - ν) / 2) + exp (-(b * (t - ν) / 2))) ^ 2

lemma peakAt_cont (b ν : ℝ) : Continuous (peakAt b ν) := by
  unfold peakAt
  exact Continuous.div (g := fun t => (exp (b * (t - ν) / 2) + exp (-(b * (t - ν) / 2))) ^ 2) (by fun_prop) (by fun_prop) fun t => (pow_pos (add_pos (exp_pos _) (exp_pos _)) 2).ne'

lemma peakAt_pos (b ν t : ℝ) : 0 < peakAt b ν t := div_pos (by norm_num) (pow_pos (add_pos (exp_pos _) (exp_pos _)) 2)

lemma infl_peakAt {b ψ t : ℝ} (hb : 0 < b) (hψ : 0 < ψ) : infl b ψ t = b * (1 + ψ) / (4 * ψ) * peakAt b (log ψ / b) t := by
  unfold infl peakAt
  have e1 : b * (t - log ψ / b) / 2 = b * t / 2 - log ψ / 2 := by field_simp
  have s1 : exp (log ψ / 2) ^ 2 = ψ := by rw [← exp_natCast_mul]; push_cast; rw [mul_div_cancel₀ _ (two_ne_zero), exp_log hψ]
  have e2 : exp (-(b * t)) = (exp (b * t / 2) ^ 2)⁻¹ := by rw [← exp_natCast_mul, exp_neg]; congr 2; push_cast; ring
  rw [e1, e2, neg_sub, exp_sub, exp_sub]
  have p := exp_pos (b * t / 2)
  have q := exp_pos (log ψ / 2)
  set u := exp (b * t / 2)
  set v := exp (log ψ / 2)
  rw [← s1]
  field_simp

lemma peakAt_between {b : ℝ} (ν t : ℝ) (hb : 0 < b) : exp (-(b * |t - ν|)) ≤ peakAt b ν t ∧ peakAt b ν t ≤ 4 * exp (-(b * |t - ν|)) := by
  have key : ∀ x : ℝ, 0 ≤ x → exp (-x) ≤ 4 / (exp (x / 2) + exp (-(x / 2))) ^ 2 ∧ 4 / (exp (x / 2) + exp (-(x / 2))) ^ 2 ≤ 4 * exp (-x) := fun x hx => by
    have p := exp_pos (x / 2)
    have e : exp (-x) = (exp (x / 2) ^ 2)⁻¹ := by rw [← exp_natCast_mul, exp_neg]; congr 2; push_cast; ring
    have e2 : exp (-(x / 2)) = (exp (x / 2))⁻¹ := exp_neg _
    have one : 1 ≤ exp (x / 2) := one_le_exp (by linarith)
    rw [e, e2]
    set u := exp (x / 2)
    have i : u⁻¹ ≤ u := (inv_le_one_of_one_le₀ one).trans one
    have ip := inv_pos.2 p
    constructor
    · rw [inv_eq_one_div, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
    · rw [← div_eq_mul_inv]; exact div_le_div_of_nonneg_left (by norm_num) (by positivity) (pow_le_pow_left₀ p.le (by linarith) 2)
  unfold peakAt
  rcases le_total ν t with l | l
  · have := key (b * (t - ν)) (mul_nonneg hb.le (sub_nonneg.2 l)); rwa [abs_of_nonneg (sub_nonneg.2 l)]
  · have := key (b * (ν - t)) (mul_nonneg hb.le (sub_nonneg.2 l))
    rw [abs_of_nonpos (sub_nonpos.2 l), neg_sub]
    rwa [show b * (t - ν) / 2 = -(b * (ν - t) / 2) by ring, neg_neg, add_comm]

lemma tail_int {b : ℝ} (hb : 0 < b) (y l r : ℝ) : (∫ t in l..r, exp (-(b * (t - y))) = (exp (-(b * (l - y))) - exp (-(b * (r - y)))) / b) ∧ ∫ t in l..r, exp (-(b * (y - t))) = (exp (-(b * (y - r))) - exp (-(b * (y - l)))) / b := by
  constructor
  · rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => -(exp (-(b * (t - y))) / b)) (fun t _ => ?_) (Continuous.intervalIntegrable (by fun_prop) _ _)]
    · ring
    · have : HasDerivAt (fun t => -(b * (t - y))) (-(b * 1)) t := (((hasDerivAt_id t).sub_const y).const_mul b).neg
      refine ((this.exp.div_const b).neg).congr_deriv ?_; field_simp
  · rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => exp (-(b * (y - t))) / b) (fun t _ => ?_) (Continuous.intervalIntegrable (by fun_prop) _ _)]
    · ring
    · have : HasDerivAt (fun t => -(b * (y - t))) (-(b * -1)) t := (((hasDerivAt_id t).const_sub y).const_mul b).neg
      refine (this.exp.div_const b).congr_deriv ?_; field_simp

/-- At least half of the stretch is on one side of a point of it. -/
lemma half_side {a e y b : ℝ} (hb : 0 < b) (h : y ∈ Icc a e) : (1 - exp (-(b * (e - a) / 2))) / b ≤ ∫ t in a..e, exp (-(b * |t - y|)) := by
  have c : Continuous fun t => exp (-(b * |t - y|)) := by fun_prop
  have split := intervalIntegral.integral_add_adjacent_intervals (c.intervalIntegrable (μ := volume) a y) (c.intervalIntegrable (μ := volume) y e)
  have l : ∫ t in a..y, exp (-(b * |t - y|)) = (1 - exp (-(b * (y - a)))) / b := by
    rw [intervalIntegral.integral_congr (g := fun t => exp (-(b * (y - t)))) fun t ht => ?_, (tail_int hb y a y).2]
    · simp
    · rw [uIcc_of_le h.1] at ht; simp only [abs_of_nonpos (sub_nonpos.2 ht.2), neg_sub]
  have r : ∫ t in y..e, exp (-(b * |t - y|)) = (1 - exp (-(b * (e - y)))) / b := by
    rw [intervalIntegral.integral_congr (g := fun t => exp (-(b * (t - y)))) fun t ht => ?_, (tail_int hb y y e).1]
    · simp
    · rw [uIcc_of_le h.2] at ht; simp only [abs_of_nonneg (sub_nonneg.2 ht.1)]
  rw [← split, l, r, ← add_div]
  refine div_le_div_of_nonneg_right ?_ hb.le
  have n1 : exp (-(b * (y - a))) ≤ 1 := exp_le_one_iff.2 (by have := mul_nonneg hb.le (sub_nonneg.2 h.1); linarith)
  have n2 : exp (-(b * (e - y))) ≤ 1 := exp_le_one_iff.2 (by have := mul_nonneg hb.le (sub_nonneg.2 h.2); linarith)
  rcases le_total (y - a) (e - y) with m | m
  · have : exp (-(b * (e - y))) ≤ exp (-(b * (e - a) / 2)) := exp_le_exp.2 (by nlinarith)
    linarith
  · have : exp (-(b * (y - a))) ≤ exp (-(b * (e - a) / 2)) := exp_le_exp.2 (by nlinarith)
    linarith

lemma off_pos {l r y : ℝ} (h : 0 < off l r y) : (y < l ∧ off l r y = l - y) ∨ (l ≤ y ∧ r < y ∧ off l r y = y - r) ∨ (y < l ∧ r < y) := by
  unfold off at *
  rcases lt_or_ge y l with a | a
  · rcases lt_or_ge r y with b | b
    · exact Or.inr (Or.inr ⟨a, b⟩)
    · exact Or.inl ⟨a, by rw [max_eq_left (by linarith : y - r ≤ l - y), max_eq_right (by linarith)]⟩
  · rcases lt_or_ge r y with b | b
    · exact Or.inr (Or.inl ⟨a, b, by rw [max_eq_right (by linarith : l - y ≤ y - r), max_eq_right (by linarith)]⟩)
    · rw [max_eq_left (max_le (by linarith) (by linarith))] at h; exact absurd h (lt_irrefl _)

lemma off_point {x y : ℝ} : off x x y = |x - y| := by
  unfold off; rw [abs_eq_max_neg, neg_sub, max_eq_right]
  rcases le_total x y with h | h
  · exact le_max_of_le_right (by linarith)
  · exact le_max_of_le_left (by linarith)

/-- An interval away from the peak expects little. -/
lemma away_int {l r y b : ℝ} (hb : 0 < b) (h : l < r) (ho : 0 < off l r y) : ∫ t in l..r, exp (-(b * |t - y|)) ≤ exp (-(b * off l r y)) / b := by
  rcases off_pos ho with ⟨a, e⟩ | ⟨-, a, e⟩ | ⟨a, c⟩
  · rw [e, intervalIntegral.integral_congr (g := fun t => exp (-(b * (t - y)))) fun t ht => ?_, (tail_int hb y l r).1]
    · exact div_le_div_of_nonneg_right (by have := exp_pos (-(b * (r - y))); linarith) hb.le
    · rw [uIcc_of_le h.le] at ht; simp only [abs_of_nonneg (show 0 ≤ t - y by linarith [ht.1])]
  · rw [e, intervalIntegral.integral_congr (g := fun t => exp (-(b * (y - t)))) fun t ht => ?_, (tail_int hb y l r).2]
    · exact div_le_div_of_nonneg_right (by have := exp_pos (-(b * (y - l))); linarith) hb.le
    · rw [uIcc_of_le h.le] at ht; simp only [abs_of_nonpos (show t - y ≤ 0 by linarith [ht.2]), neg_sub]
  · linarith

section
variable {b ν a e : ℝ} (hb : 0 < b) (h : a < e)
include hb h

lemma peakAt_own : exp (-(b * |clip a e ν - ν|)) * ((1 - exp (-(b * (e - a) / 2))) / b) ≤ ∫ t in a..e, peakAt b ν t := by
  refine (mul_le_mul_of_nonneg_left (half_side hb (clip_mem h.le ν)) (exp_pos _).le).trans ?_
  rw [← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_mono_on h.le (Continuous.intervalIntegrable (by fun_prop) _ _) ((peakAt_cont b ν).intervalIntegrable _ _) fun t ht => ?_
  refine le_trans (le_of_eq ?_) (peakAt_between ν t hb).1
  rw [← exp_add, clip_dist (ν := ν) ht]; ring_nf

lemma peakAt_own_pos : 0 < ∫ t in a..e, peakAt b ν t := intervalIntegral.intervalIntegral_pos_of_pos ((peakAt_cont b ν).intervalIntegrable _ _) (peakAt_pos b ν) h

lemma peakAt_failure {x : ℝ} (hx : x ∈ Icc a e) : log (peakAt b ν x / ∫ t in a..e, peakAt b ν t) ≤ log b + log (ci b x (e - a)) - b * off x x (clip a e ν) := by
  have g := gone' hb (sub_pos.2 h)
  have I := peakAt_own_pos (ν := ν) hb h
  have q : peakAt b ν x / ∫ t in a..e, peakAt b ν t ≤ b * ci b x (e - a) * exp (-(b * off x x (clip a e ν))) := by
    rw [div_le_iff₀ I]
    have m : 4 / (1 - exp (-(b * (e - a) / 2))) ≤ ci b x (e - a) := div_le_div_of_nonneg_right (le_max_left _ _) g.le
    calc peakAt b ν x ≤ 4 * exp (-(b * |x - ν|)) := (peakAt_between ν x hb).2
      _ = b * (4 / (1 - exp (-(b * (e - a) / 2)))) * exp (-(b * off x x (clip a e ν))) * (exp (-(b * |clip a e ν - ν|)) * ((1 - exp (-(b * (e - a) / 2))) / b)) := by
          have : exp (-(b * |x - ν|)) = exp (-(b * |x - clip a e ν|)) * exp (-(b * |clip a e ν - ν|)) := by rw [← exp_add, clip_dist hx]; ring_nf
          rw [off_point, this]; field_simp
      _ ≤ _ := mul_le_mul (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left m hb.le) (exp_pos _).le) (peakAt_own hb h) (mul_nonneg (exp_pos _).le (div_nonneg g.le hb.le)) (mul_nonneg (mul_nonneg hb.le (ci_pos hb (sub_pos.2 h)).le) (exp_pos _).le)
  refine (log_le_log (div_pos (peakAt_pos _ _ _) I) q).trans (le_of_eq ?_)
  rw [log_mul (mul_pos hb (ci_pos hb (sub_pos.2 h))).ne' (exp_pos _).ne', log_mul hb.ne' (ci_pos hb (sub_pos.2 h)).ne', log_exp]; ring

lemma share_le_one {g : ℝ → ℝ} {l r : ℝ} (hi : IntervalIntegrable g volume a e) (hg : ∀ t ∈ Icc a e, 0 ≤ g t) (hI : 0 < ∫ t in a..e, g t) (hlr : l < r) (hl : a ≤ l) (hr : r ≤ e) : (∫ t in l..r, g t) / ∫ t in a..e, g t ≤ 1 := by
  rw [div_le_one hI]
  refine intervalIntegral.integral_mono_interval hl hlr.le hr ?_ hi
  filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht using hg t ⟨ht.1.le, ht.2⟩

lemma peakAt_count {l r : ℝ} (hlr : l < r) (hl : a ≤ l) (hr : r ≤ e) : log ((∫ t in l..r, peakAt b ν t) / ∫ t in a..e, peakAt b ν t) ≤ min 0 (log (ci b l (e - a)) - b * off l r (clip a e ν)) := by
  have g := gone' hb (sub_pos.2 h)
  have I := peakAt_own_pos (ν := ν) hb h
  have I' := peakAt_own_pos (ν := ν) hb hlr
  have c := ci_pos (l := l) hb (sub_pos.2 h)
  have one := share_le_one hb h ((peakAt_cont b ν).intervalIntegrable _ _) (fun t _ => (peakAt_pos b ν t).le) I hlr hl hr
  refine le_min (log_nonpos (div_pos I' I).le one) ?_
  rcases eq_or_lt_of_le (show 0 ≤ off l r (clip a e ν) from le_max_left _ _) with o | o
  · rw [← o, mul_zero, sub_zero]
    exact (log_nonpos (div_pos I' I).le one).trans (log_nonneg (ci_big hb (sub_pos.2 h)))
  · have q : (∫ t in l..r, peakAt b ν t) / ∫ t in a..e, peakAt b ν t ≤ ci b l (e - a) * exp (-(b * off l r (clip a e ν))) := by
      rw [div_le_iff₀ I]
      have m : 4 / (1 - exp (-(b * (e - a) / 2))) ≤ ci b l (e - a) := div_le_div_of_nonneg_right (le_max_left _ _) g.le
      calc ∫ t in l..r, peakAt b ν t ≤ ∫ t in l..r, 4 * exp (-(b * |clip a e ν - ν|)) * exp (-(b * |t - clip a e ν|)) := by
            refine intervalIntegral.integral_mono_on hlr.le ((peakAt_cont b ν).intervalIntegrable _ _) (Continuous.intervalIntegrable (by fun_prop) _ _) fun t ht => ?_
            refine (peakAt_between ν t hb).2.trans (le_of_eq ?_)
            rw [mul_assoc, ← exp_add, clip_dist (e := e) (a := a) ⟨hl.trans ht.1, ht.2.trans hr⟩]; ring_nf
        _ ≤ 4 * exp (-(b * |clip a e ν - ν|)) * (exp (-(b * off l r (clip a e ν))) / b) := by
            rw [intervalIntegral.integral_const_mul]; exact mul_le_mul_of_nonneg_left (away_int hb hlr o) (by positivity)
        _ = 4 / (1 - exp (-(b * (e - a) / 2))) * exp (-(b * off l r (clip a e ν))) * (exp (-(b * |clip a e ν - ν|)) * ((1 - exp (-(b * (e - a) / 2))) / b)) := by field_simp
        _ ≤ _ := mul_le_mul (mul_le_mul_of_nonneg_right m (exp_pos _).le) (peakAt_own hb h) (mul_nonneg (exp_pos _).le (div_nonneg g.le hb.le)) (mul_nonneg c.le (exp_pos _).le)
    refine (log_le_log (div_pos I' I) q).trans (le_of_eq ?_)
    rw [log_mul c.ne' (exp_pos _).ne', log_exp]; ring
end

end Surpyval.GrowthInflectionShares
