import SurpyvalProofs.MeasureMoments
import Mathlib.NumberTheory.ZetaValues

/-!
# Five of Newton's steps give the Weibull with the mean and the variance of the ages

Theorem 1 of `docs/proofs/direct_moments_and_spacings.rst`, with Lemmas 1 and 2 as far as its proof uses them. `G = logRatio` is that of `MeasureMoments.lean`.

* `logRatio_convex`, `root_concave`: `G` is convex and its root is concave, on the ages from 0.
* `one_step`: from any `t` up to the root `t'` of `G(t) = c` a step goes up, does not pass `t'`, and leaves at most `e / (2 - e)` of the share `e` of the way that was left.
* `five_steps`: from the start of the page, five steps bring `t = 1 / beta` within `2.3e-17` of itself, whatever `c > 0` is.
* `five_steps_sample`: the shape of the Weibull with the mean and the variance of the ages, within `1e-16` of itself, for every sample.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureFiveSteps

open MeasureMoments

/-! ## `G` as a limit -/

/-- One term of the other sum: `log (t + 1 + m) - log (t + 1/2 + m)`. -/
noncomputable def gap (m : ℕ) (t : ℝ) : ℝ := log (t + (1 + m)) - log (t + (1 / 2 + m))

/-- The sums: `2 t log 2` and the first terms, taken from their values at 0. -/
noncomputable def upTo (n : ℕ) (t : ℝ) : ℝ := 2 * t * log 2 + ∑ m ∈ Finset.range (n + 1), (gap m t - gap m 0)

/-- By the doubling formula of the Gamma function. -/
lemma logRatio_doubled {t : ℝ} (ht : 0 ≤ t) : logRatio t = 2 * t * log 2 + (log (Gamma (t + 1 / 2)) - log (Gamma (t + 1))) - log √π := by
  have g1 : 0 < Gamma (t + 1 / 2) := Gamma_pos_of_pos (by linarith)
  have g2 : 0 < Gamma (t + 1) := Gamma_pos_of_pos (by linarith)
  have g3 : 0 < Gamma (1 + 2 * t) := Gamma_pos_of_pos (by linarith)
  have e := congrArg log (Gamma_mul_Gamma_add_half_of_pos (s := t + 1 / 2) (by linarith))
  rw [show t + 1 / 2 + 1 / 2 = t + 1 by ring, show 2 * (t + 1 / 2) = 1 + 2 * t by ring, show 1 - (1 + 2 * t) = -(2 * t) by ring, log_mul g1.ne' g2.ne',
    log_mul (by positivity) (by positivity), log_mul g3.ne' (by positivity), log_rpow two_pos] at e
  rw [logRatio, add_comm 1 t]
  linarith

lemma upTo_tendsto {t : ℝ} (ht : 0 ≤ t) : Tendsto (fun n => upTo n t) atTop (𝓝 (logRatio t)) := by
  have lim : ∀ t, 0 ≤ t → Tendsto (fun n => BohrMollerup.logGammaSeq (t + 1 / 2) n - BohrMollerup.logGammaSeq (t + 1) n) atTop
      (𝓝 (log (Gamma (t + 1 / 2)) - log (Gamma (t + 1)))) := fun t ht =>
    (BohrMollerup.tendsto_log_gamma (by linarith)).sub (BohrMollerup.tendsto_log_gamma (by linarith))
  have e : logRatio t = 2 * t * log 2 + ((log (Gamma (t + 1 / 2)) - log (Gamma (t + 1))) - (log (Gamma (0 + 1 / 2)) - log (Gamma (0 + 1)))) := by
    have e0 := logRatio_doubled le_rfl
    rw [logRatio_zero] at e0
    rw [logRatio_doubled ht]; linarith
  rw [e]
  refine (((lim t ht).sub (lim 0 le_rfl)).const_add (2 * t * log 2)).congr fun n => ?_
  have e1 : ∀ t : ℝ, BohrMollerup.logGammaSeq (t + 1 / 2) n - BohrMollerup.logGammaSeq (t + 1) n = -(1 / 2) * log n + ∑ m ∈ Finset.range (n + 1), gap m t := by
    intro t
    simp only [BohrMollerup.logGammaSeq, gap, Finset.sum_sub_distrib, add_assoc]
    ring
  rw [e1, e1, upTo, Finset.sum_sub_distrib]; ring

section terms
variable (m : ℕ) {t : ℝ}

lemma gap_ends (ht : 0 ≤ t) : 0 < t + (1 / 2 + m) ∧ t + (1 / 2 + (m : ℝ)) < t + (1 + m) := by
  have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
  constructor <;> linarith

lemma hasDeriv_gap (ht : 0 ≤ t) : HasDerivAt (gap m) ((t + (1 + m))⁻¹ - (t + (1 / 2 + m))⁻¹) t := by
  obtain ⟨h1, h2⟩ := gap_ends m ht
  have d : ∀ k : ℝ, 0 < t + k → HasDerivAt (fun t => log (t + k)) (t + k)⁻¹ t := fun k hk => by
    simpa using ((hasDerivAt_id t).add_const k).log hk.ne'
  exact (d _ (h1.trans h2)).sub (d _ h1)

lemma hasDeriv2_gap (ht : 0 ≤ t) : HasDerivAt (fun t : ℝ => (t + (1 + (m : ℝ)))⁻¹ - (t + (1 / 2 + (m : ℝ)))⁻¹) ((t + (1 / 2 + m))⁻¹ ^ 2 - (t + (1 + m))⁻¹ ^ 2) t := by
  obtain ⟨h1, h2⟩ := gap_ends m ht
  have d : ∀ k : ℝ, 0 < t + k → HasDerivAt (fun t : ℝ => (t + k)⁻¹) (-(t + k)⁻¹ ^ 2) t := fun k hk =>
    (((hasDerivAt_id t).add_const k).inv hk.ne').congr_deriv (by simp [div_eq_mul_inv])
  exact ((d _ (h1.trans h2)).sub (d _ h1)).congr_deriv (by ring)

lemma gap_bends (ht : 0 ≤ t) : 0 ≤ (t + (1 / 2 + (m : ℝ)))⁻¹ ^ 2 - (t + (1 + m))⁻¹ ^ 2 := by
  obtain ⟨h1, h2⟩ := gap_ends m ht
  have k := inv_anti₀ h1 h2.le
  have k0 : 0 < (t + (1 + (m : ℝ)))⁻¹ := inv_pos.mpr (h1.trans h2)
  nlinarith

lemma gap_falls (ht : 0 ≤ t) : gap m t - gap m 0 ≤ 0 := by
  obtain ⟨h1, h2⟩ := gap_ends m ht
  obtain ⟨h3, h4⟩ := gap_ends m (le_refl (0 : ℝ))
  have p1 := h1.trans h2
  have p2 := h3.trans h4
  have k : (t + (1 + (m : ℝ))) * (0 + (1 / 2 + m)) ≤ (0 + (1 + m)) * (t + (1 / 2 + m)) := by nlinarith
  have := log_le_log (mul_pos p1 h3) k
  rw [log_mul p1.ne' h3.ne', log_mul p2.ne' h1.ne'] at this
  unfold gap; linarith

/-- `-log (1 - s) - s - s ^ 2 / 2` does not fall on `0 ≤ s < 1`. -/
lemma tail_mono : MonotoneOn (fun s : ℝ => -log (1 - s) - s - s ^ 2 / 2) (Ico 0 1) := by
  have d : ∀ s : ℝ, s < 1 → HasDerivAt (fun s : ℝ => -log (1 - s) - s - s ^ 2 / 2) (s ^ 2 / (1 - s)) s := by
    intro s hs
    have h0 : 1 - s ≠ 0 := by linarith
    have h1 := ((((hasDerivAt_id s).const_sub 1).log h0).neg.sub (hasDerivAt_id s)).sub ((hasDerivAt_pow 2 s).div_const 2)
    refine h1.congr_deriv ?_
    simp only [id]; field_simp; ring
  refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ico 0 1) (fun s hs => (d s hs.2).continuousAt.continuousWithinAt)
    (f' := fun s => s ^ 2 / (1 - s)) (fun s hs => ?_) fun s hs => ?_
  · exact (d s (interior_subset hs).2).hasDerivWithinAt
  · have := (interior_subset hs).2
    exact div_nonneg (sq_nonneg s) (by linarith)

/-- What makes the root concave, for one term: it is at most `t g'(t) - t ^ 2 g''(t) / 2`, as `g'` is concave. -/
lemma gap_under (ht : 0 ≤ t) : gap m t - gap m 0 ≤ t * ((t + (1 + m))⁻¹ - (t + (1 / 2 + m))⁻¹) - t ^ 2 / 2 * ((t + (1 / 2 + m))⁻¹ ^ 2 - (t + (1 + m))⁻¹ ^ 2) := by
  have one : ∀ p : ℝ, 0 < p → log (t + p) - log (0 + p) - t * (t + p)⁻¹ - t ^ 2 / 2 * (t + p)⁻¹ ^ 2 =
      -log (1 - t / (t + p)) - t / (t + p) - (t / (t + p)) ^ 2 / 2 := by
    intro p hp
    have h1 : 0 < t + p := by linarith
    have e : 1 - t / (t + p) = p / (t + p) := by field_simp; ring
    rw [e, log_div hp.ne' h1.ne', zero_add]
    field_simp; ring
  have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
  have p1 : (0 : ℝ) < 1 / 2 + m := by linarith
  have p2 : (0 : ℝ) < 1 + m := by linarith
  have inI : ∀ p : ℝ, 0 < p → t / (t + p) ∈ Ico (0 : ℝ) 1 := fun p hp => ⟨by positivity, (div_lt_one (by linarith)).mpr (by linarith)⟩
  have k := tail_mono (inI _ p2) (inI _ p1) (div_le_div_of_nonneg_left ht (by linarith) (by linarith))
  have e1 := one _ p1
  have e2 := one _ p2
  simp only at k
  rw [← e1, ← e2] at k
  unfold gap; nlinarith

end terms

section sums
variable (n : ℕ) {t : ℝ}

/-- the slope of `upTo` -/
noncomputable def upTo1 (t : ℝ) : ℝ := 2 * log 2 + ∑ m ∈ Finset.range (n + 1), ((t + (1 + (m : ℝ)))⁻¹ - (t + (1 / 2 + (m : ℝ)))⁻¹)
/-- its curvature -/
noncomputable def upTo2 (t : ℝ) : ℝ := ∑ m ∈ Finset.range (n + 1), ((t + (1 / 2 + (m : ℝ)))⁻¹ ^ 2 - (t + (1 + (m : ℝ)))⁻¹ ^ 2)

lemma hasDeriv_upTo (ht : 0 ≤ t) : HasDerivAt (upTo n) (upTo1 n t) t := by
  have h1 : HasDerivAt (fun t : ℝ => 2 * t * log 2) (2 * log 2) t := by
    simpa using ((hasDerivAt_id t).const_mul 2).mul_const (log 2)
  have h2 := HasDerivAt.fun_sum (u := Finset.range (n + 1)) fun m _ => (hasDeriv_gap m ht).sub_const (gap m 0)
  exact h1.add h2

lemma hasDeriv_upTo1 (ht : 0 ≤ t) : HasDerivAt (upTo1 n) (upTo2 n t) t :=
  (HasDerivAt.fun_sum (u := Finset.range (n + 1)) fun m _ => hasDeriv2_gap m ht).const_add (2 * log 2)

lemma upTo2_nonneg (ht : 0 ≤ t) : 0 ≤ upTo2 n t := Finset.sum_nonneg fun m _ => gap_bends m ht

lemma upTo_zero : upTo n 0 = 0 := by simp [upTo]

lemma upTo_under (ht : 0 ≤ t) : upTo n t ≤ t * upTo1 n t - t ^ 2 / 2 * upTo2 n t := by
  have k := Finset.sum_le_sum fun m (_ : m ∈ Finset.range (n + 1)) => gap_under m ht
  rw [Finset.sum_sub_distrib (f := fun m : ℕ => t * ((t + (1 + (m : ℝ)))⁻¹ - (t + (1 / 2 + (m : ℝ)))⁻¹)), ← Finset.mul_sum, ← Finset.mul_sum] at k
  unfold upTo upTo1 upTo2; linarith

/-- The sums fall to `G`. -/
lemma le_upTo (ht : 0 ≤ t) : logRatio t ≤ upTo n t := by
  have anti : Antitone fun n => upTo n t := antitone_nat_of_succ_le fun n => by
    unfold upTo
    rw [Finset.sum_range_succ _ (n + 1)]
    linarith [gap_falls (n + 1) ht]
  exact anti.le_of_tendsto (upTo_tendsto ht) n

lemma logRatio_pos (ht : 0 < t) : 0 < logRatio t := by
  have := logRatio_mono (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht.le) ht
  rwa [logRatio_zero] at this

lemma upTo_convex : ConvexOn ℝ (Ici 0) (upTo n) := by
  refine convexOn_of_hasDerivWithinAt2_nonneg (convex_Ici 0) (fun t ht => (hasDeriv_upTo n ht).continuousAt.continuousWithinAt)
    (f' := upTo1 n) (f'' := upTo2 n) (fun t ht => ?_) (fun t ht => ?_) fun t ht => ?_
  all_goals have h0 := mem_Ici.mp (interior_subset ht)
  · exact (hasDeriv_upTo n h0).hasDerivWithinAt
  · exact (hasDeriv_upTo1 n h0).hasDerivWithinAt
  · exact upTo2_nonneg n h0

lemma upTo_root_concave : ConcaveOn ℝ (Ici 0) fun t => √(upTo n t) := by
  have pos : ∀ t ∈ interior (Ici (0 : ℝ)), 0 < t ∧ 0 < upTo n t := by
    intro t ht
    rw [interior_Ici] at ht
    exact ⟨ht, (logRatio_pos ht).trans_le (le_upTo n (le_of_lt ht))⟩
  refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Ici 0) (fun t ht => ((hasDeriv_upTo n ht).continuousAt.sqrt).continuousWithinAt)
    (f' := fun t => upTo1 n t / (2 * √(upTo n t)))
    (f'' := fun t => (upTo2 n t * (2 * √(upTo n t)) - upTo1 n t * (2 * (upTo1 n t / (2 * √(upTo n t))))) / (2 * √(upTo n t)) ^ 2) (fun t ht => ?_) (fun t ht => ?_) fun t ht => ?_
  all_goals obtain ⟨h0, hp⟩ := pos t ht
  · exact ((hasDeriv_upTo n h0.le).sqrt hp.ne').hasDerivWithinAt
  · have hs : 0 < √(upTo n t) := sqrt_pos.mpr hp
    exact ((hasDeriv_upTo1 n h0.le).div (((hasDeriv_upTo n h0.le).sqrt hp.ne').const_mul 2) (by positivity)).hasDerivWithinAt
  · have hs : 0 < √(upTo n t) := sqrt_pos.mpr hp
    refine div_nonpos_of_nonpos_of_nonneg ?_ (sq_nonneg _)
    have e : upTo2 n t * (2 * √(upTo n t)) - upTo1 n t * (2 * (upTo1 n t / (2 * √(upTo n t)))) = (2 * upTo n t * upTo2 n t - upTo1 n t ^ 2) / √(upTo n t) := by
      have := sq_sqrt hp.le
      field_simp
      rw [this]
    rw [e]
    refine div_nonpos_of_nonpos_of_nonneg ?_ hs.le
    have k1 := upTo_under n h0.le
    have k2 := upTo2_nonneg n h0.le
    nlinarith [mul_le_mul_of_nonneg_right k1 k2, sq_nonneg (upTo1 n t - t * upTo2 n t)]

end sums

/-! ## Lemmas 1 and 2, as far as they are used -/

/-- **Lemma 1**, in part: `G` is convex. -/
theorem logRatio_convex : ConvexOn ℝ (Ici 0) logRatio := by
  refine ⟨convex_Ici 0, fun x hx y hy a b ha hb hab => ?_⟩
  exact le_of_tendsto_of_tendsto' (upTo_tendsto (convex_Ici (0 : ℝ) hx hy ha hb hab)) (((upTo_tendsto hx).const_mul a).add ((upTo_tendsto hy).const_mul b))
    fun n => (upTo_convex n).2 hx hy ha hb hab

/-- **Lemma 2**: the root of `G` is concave. -/
theorem root_concave : ConcaveOn ℝ (Ici 0) fun t => √(logRatio t) := by
  have lim : ∀ t ∈ Ici (0 : ℝ), Tendsto (fun n => √(upTo n t)) atTop (𝓝 √(logRatio t)) := fun t ht => (upTo_tendsto ht).sqrt
  refine ⟨convex_Ici 0, fun x hx y hy a b ha hb hab => ?_⟩
  exact le_of_tendsto_of_tendsto' (((lim x hx).const_mul a).add ((lim y hy).const_mul b)) (lim _ (convex_Ici (0 : ℝ) hx hy ha hb hab))
    fun n => (upTo_root_concave n).2 hx hy ha hb hab

lemma logRatio_one : logRatio 1 = log 2 := by
  have e1 : Gamma (1 + 2 * 1) = 2 := by
    have := Gamma_nat_eq_factorial 2
    norm_num at this ⊢
  have e2 : Gamma (1 + 1) = 1 := by norm_num
  rw [logRatio, e1, e2, log_one]; ring

/-- `G(t) ≤ 2 t log 2`. -/
lemma logRatio_le_line {t : ℝ} (ht : 0 ≤ t) : logRatio t ≤ 2 * log 2 * t := by
  refine (le_upTo 0 ht).trans ?_
  have := gap_falls 0 ht
  simp only [upTo, zero_add, Finset.range_one, Finset.sum_singleton]
  linarith

/-- `G(t) ≤ π ^ 2 t ^ 2 / 6`. -/
lemma logRatio_le_square {t : ℝ} (ht : 0 ≤ t) : logRatio t ≤ π ^ 2 / 6 * t ^ 2 := by
  have k := rise_is_limit le_rfl ht
  rw [logRatio_zero, sub_zero] at k
  refine le_of_tendsto k (Eventually.of_forall fun n => ?_)
  have one : ∀ m : ℕ, term m t - term m 0 ≤ t ^ 2 * (1 / ((m + 1 : ℕ) : ℝ) ^ 2) := by
    intro m
    have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
    have e : term m t - term m 0 = log ((1 + t + m) ^ 2 / ((1 + 2 * t + m) * (1 + m))) := by
      rw [log_div (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_pow]
      simp only [term, mul_zero, add_zero]; push_cast; ring
    rw [e]
    refine (log_le_sub_one_of_pos (by positivity)).trans ?_
    push_cast
    have e2 : (1 + t + m) ^ 2 / ((1 + 2 * t + m) * (1 + m)) - 1 = t ^ 2 * (1 / ((1 + 2 * t + m) * (1 + m))) := by field_simp; ring
    rw [e2]
    refine mul_le_mul_of_nonneg_left (one_div_le_one_div_of_le (by positivity) ?_) (sq_nonneg t)
    nlinarith
  refine (Finset.sum_le_sum fun m _ => one m).trans ?_
  rw [← Finset.mul_sum, mul_comm]
  refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg t)
  have hs : HasSum (fun m : ℕ => 1 / ((m + 1 : ℕ) : ℝ) ^ 2) (π ^ 2 / 6) := by
    have := (hasSum_nat_add_iff' 1).mpr hasSum_zeta_two
    simpa using this
  exact sum_le_hasSum _ (fun m _ => by positivity) hs

/-! ## The step -/

/-- The step of the page: Newton's, for the root of `G`. The slope of `G` is `2 psi (1 + 2 t) - 2 psi (1 + t)` (`step_slope_eq`). -/
noncomputable def step (c t : ℝ) : ℝ := t + 2 * √(logRatio t) * (√c - √(logRatio t)) / deriv logRatio t

/-- Where the steps start. -/
noncomputable def start (c : ℝ) : ℝ := max (√(6 * c) / π) (c / (2 * log 2))

lemma hasDeriv_spreadLog {t : ℝ} (ht : 0 < t) :
    HasDerivAt logRatio (2 * (deriv Gamma (1 + 2 * t) / Gamma (1 + 2 * t)) - 2 * (deriv Gamma (1 + t) / Gamma (1 + t))) t := by
  have d : ∀ s : ℝ, 0 < s → HasDerivAt (fun s => log (Gamma s)) (deriv Gamma s / Gamma s) s := fun s hs => by
    have hd : DifferentiableAt ℝ Gamma s := differentiableAt_Gamma fun m =>
      (neg_lt_iff_pos_add.mpr (add_pos_of_pos_of_nonneg hs (Nat.cast_nonneg m))).ne'
    exact hd.hasDerivAt.log (Gamma_pos_of_pos hs).ne'
  have i1 : HasDerivAt (fun t : ℝ => 1 + 2 * t) 2 t := by simpa using ((hasDerivAt_id t).const_mul 2).const_add 1
  have i2 : HasDerivAt (fun t : ℝ => 1 + t) 1 t := (hasDerivAt_id t).const_add 1
  have h1 : HasDerivAt (fun t : ℝ => log (Gamma (1 + 2 * t))) (deriv Gamma (1 + 2 * t) / Gamma (1 + 2 * t) * 2) t :=
    HasDerivAt.comp (h₂ := fun s => log (Gamma s)) (h := fun t : ℝ => 1 + 2 * t) t (d (1 + 2 * t) (by linarith)) i1
  have h2 : HasDerivAt (fun t : ℝ => log (Gamma (1 + t))) (deriv Gamma (1 + t) / Gamma (1 + t) * 1) t :=
    HasDerivAt.comp (h₂ := fun s => log (Gamma s)) (h := fun t : ℝ => 1 + t) t (d (1 + t) (by linarith)) i2
  have h3 := h1.sub (h2.const_mul 2)
  rw [mul_one, mul_comm _ (2 : ℝ)] at h3
  exact h3

/-- The slope of `G`, with `psi = Gamma' / Gamma`. -/
lemma step_slope_eq {t : ℝ} (ht : 0 < t) :
    deriv logRatio t = 2 * (deriv Gamma (1 + 2 * t) / Gamma (1 + 2 * t)) - 2 * (deriv Gamma (1 + t) / Gamma (1 + t)) := (hasDeriv_spreadLog ht).deriv

variable {c t t' : ℝ}

/-- **One step.** Let `t'` be the root of `G = c`, and `0 < t ≤ t'`. The step from `t` goes up and does not pass `t'`; and of the share `e = 1 - t / t'` of the way that was left it leaves
at most `e / (2 - e)`. -/
theorem one_step (ht : 0 < t) (htt : t ≤ t') (hc : logRatio t' = c) :
    t ≤ step c t ∧ step c t ≤ t' ∧ 1 - step c t / t' ≤ (1 - t / t') ^ 2 / (2 - (1 - t / t')) := by
  have ht' := ht.trans_le htt
  rcases htt.eq_or_lt with rfl | hlt
  · have e : step c t = t := by rw [step, hc, sub_self, mul_zero, zero_div, add_zero]
    rw [e, div_self ht.ne']; norm_num
  have h1 := logRatio_pos ht
  have h2 := logRatio_mono (mem_Ici.mpr ht.le) (mem_Ici.mpr ht'.le) hlt
  rw [hc] at h2
  have c0 := h1.trans h2
  set D := deriv logRatio t with hD
  have hd : HasDerivAt logRatio D t := by rw [hD, step_slope_eq ht]; exact hasDeriv_spreadLog ht
  set x := √(logRatio t) with hx
  set y := √c with hy
  have x0 : 0 < x := sqrt_pos.mpr h1
  have xy : x < y := sqrt_lt_sqrt h1.le h2
  have ex : x ^ 2 = logRatio t := sq_sqrt h1.le
  have ey : y ^ 2 = c := sq_sqrt c0.le
  have hL : 0 < t' - t := sub_pos.mpr hlt
  -- the slope is at most that of the line to the root
  have s1 : D * (t' - t) ≤ y ^ 2 - x ^ 2 := by
    have := logRatio_convex.le_slope_of_hasDerivAt (mem_Ici.mpr ht.le) (mem_Ici.mpr ht'.le) hlt hd
    rw [slope_def_field, le_div_iff₀ hL, hc] at this
    rwa [ey, ex]
  -- the root of `G` lies under its tangent
  have s2 : (y - x) * (2 * x) ≤ D * (t' - t) := by
    have := root_concave.slope_le_of_hasDerivAt (mem_Ici.mpr ht.le) (mem_Ici.mpr ht'.le) hlt (hd.sqrt h1.ne')
    rw [slope_def_field, div_le_iff₀ hL, hc] at this
    have k : D / (2 * x) * (t' - t) = D * (t' - t) / (2 * x) := by ring
    rwa [k, le_div_iff₀ (by positivity)] at this
  have D0 : 0 < D := by
    have k : 0 < D * (t' - t) := lt_of_lt_of_le (mul_pos (sub_pos.mpr xy) (by positivity)) s2
    exact pos_of_mul_pos_left k hL.le
  -- and above its chord from 0
  have s3 : t / t' * y ≤ x := by
    have k := root_concave.2 (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht'.le) (show 0 ≤ 1 - t / t' from sub_nonneg.mpr ((div_le_one ht').mpr htt)) (show 0 ≤ t / t' by positivity)
      (sub_add_cancel _ _)
    simp only [smul_eq_mul, logRatio_zero, sqrt_zero, mul_zero, zero_add, div_mul_cancel₀ _ ht'.ne', hc] at k
    exact k
  have es : step c t - t = 2 * x * (y - x) / D := by rw [step]; ring
  have g0 : 0 < 2 * x * (y - x) / D := by have := sub_pos.mpr xy; positivity
  have g1 : 2 * x * (y - x) / D ≤ t' - t := by rw [div_le_iff₀ D0]; linarith
  -- the step is long enough
  have g2 : 2 * x / (y + x) * (t' - t) ≤ 2 * x * (y - x) / D := by
    rw [le_div_iff₀ D0, div_mul_eq_mul_div, div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
    nlinarith [mul_le_mul_of_nonneg_left s1 (show 0 ≤ 2 * x by linarith)]
  refine ⟨by linarith, by linarith, ?_⟩
  set r := t / t' with hr
  have r0 : 0 < r := div_pos ht ht'
  have r1 : r < 1 := (div_lt_one ht').mpr hlt
  have er : t = r * t' := by rw [hr]; field_simp
  have k1 : 2 * r / (1 + r) ≤ 2 * x / (y + x) := by
    rw [div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith
  have k2 : r + 2 * r / (1 + r) * (1 - r) ≤ step c t / t' := by
    rw [le_div_iff₀ ht']
    have : 2 * r / (1 + r) * (t' - t) ≤ step c t - t := by rw [es]; exact (mul_le_mul_of_nonneg_right k1 hL.le).trans g2
    have e2 : (r + 2 * r / (1 + r) * (1 - r)) * t' = t + 2 * r / (1 + r) * (t' - t) := by rw [er]; ring
    rw [e2]; linarith
  have e3 : (1 - r) ^ 2 / (2 - (1 - r)) = 1 - (r + 2 * r / (1 + r) * (1 - r)) := by
    have : 1 + r ≠ 0 := by linarith
    rw [show 2 - (1 - r) = 1 + r by ring]; field_simp; ring
  rw [e3]; linarith

/-- The start is not above the root, and at least half of it. -/
theorem start_is (ht : 0 < t') (hc : logRatio t' = c) : t' / 2 ≤ start c ∧ start c ≤ t' := by
  have c0 : 0 < c := hc ▸ logRatio_pos ht
  have l0 : 0 < log 2 := log_pos one_lt_two
  constructor
  · rcases le_total 1 t' with h1 | h1
    · refine le_max_of_le_right ?_
      -- `G(1) = log 2` is at most the chord from 0
      have k := logRatio_convex.2 (mem_Ici.mpr le_rfl) (mem_Ici.mpr ht.le) (show 0 ≤ 1 - 1 / t' from sub_nonneg.mpr ((div_le_one ht).mpr h1)) (show 0 ≤ 1 / t' by positivity)
        (sub_add_cancel _ _)
      simp only [smul_eq_mul, logRatio_zero, mul_zero, zero_add, one_div_mul_cancel ht.ne', logRatio_one, hc] at k
      rw [le_div_iff₀ (by positivity)]
      have : log 2 * t' ≤ c := by
        have := mul_le_mul_of_nonneg_right k ht.le
        rwa [mul_right_comm, one_div_mul_cancel ht.ne', one_mul] at this
      linarith
    · refine le_max_of_le_left ?_
      have k := root_concave.2 (mem_Ici.mpr le_rfl) (mem_Ici.mpr zero_le_one) (show 0 ≤ 1 - t' by linarith) ht.le (sub_add_cancel _ _)
      simp only [smul_eq_mul, logRatio_zero, sqrt_zero, mul_zero, zero_add, mul_one, logRatio_one, hc] at k
      rw [le_div_iff₀ pi_pos, sqrt_mul (by norm_num)]
      have a1 : π / 2 ≤ √6 * √(log 2) := by
        rw [← sqrt_mul (by norm_num)]
        refine le_sqrt_of_sq_le ?_
        have := log_two_gt_d9
        nlinarith [pi_lt_d2, pi_pos]
      nlinarith [mul_le_mul_of_nonneg_left k (sqrt_nonneg 6)]
  · refine max_le ?_ ?_
    · rw [div_le_iff₀ pi_pos]
      refine sqrt_le_iff.mpr ⟨by positivity, ?_⟩
      have := logRatio_le_square ht.le
      rw [hc] at this; nlinarith
    · rw [div_le_iff₀ (by positivity)]
      have := logRatio_le_line ht.le
      rw [hc] at this; linarith

/-- `t_k`: the `k`-th point of the page. -/
noncomputable def stepped (c : ℝ) (k : ℕ) : ℝ := (step c)^[k] (start c)

/-- **Theorem 1.** For every `c > 0` there is exactly one root `t'` above 0 of `G(t) = c`. The points of the page start at half of it or above, rise, and never pass it; each step leaves
at most `e ^ 2 / (2 - e)` of the share `e` of the root that was missing; and after 0, 1, ..., 5 steps at most 1/2, 1/6, 1/66, 1/8646, 1/149497986 and `2.3e-17` of it is missing. -/
theorem five_steps (hc : 0 < c) : ∃! t', (0 < t' ∧ logRatio t' = c) ∧
    t' / 2 ≤ stepped c 0 ∧ (∀ k, stepped c k ≤ stepped c (k + 1) ∧ stepped c k ≤ t' ∧
      1 - stepped c (k + 1) / t' ≤ (1 - stepped c k / t') ^ 2 / (2 - (1 - stepped c k / t'))) ∧
    1 - stepped c 0 / t' ≤ 1 / 2 ∧ 1 - stepped c 1 / t' ≤ 1 / 6 ∧ 1 - stepped c 2 / t' ≤ 1 / 66 ∧ 1 - stepped c 3 / t' ≤ 1 / 8646 ∧
    1 - stepped c 4 / t' ≤ 1 / 149497986 ∧ 1 - stepped c 5 / t' ≤ 2.3e-17 := by
  obtain ⟨t', ⟨h0, hr⟩, honly⟩ := one_shape hc
  refine ⟨t', ⟨⟨h0, hr⟩, ?_⟩, fun t'' h => honly t'' h.1⟩
  obtain ⟨s1, s2⟩ := start_is h0 hr
  have next : ∀ k, stepped c (k + 1) = step c (stepped c k) := fun k => Function.iterate_succ_apply' _ _ _
  have inside : ∀ k, 0 < stepped c k ∧ stepped c k ≤ t' := by
    intro k
    induction k with
    | zero => exact ⟨lt_of_lt_of_le (by positivity) s1, s2⟩
    | succ k ih =>
      obtain ⟨k1, k2, -⟩ := one_step ih.1 ih.2 hr
      rw [next]; exact ⟨ih.1.trans_le k1, k2⟩
  have all := fun k => one_step (inside k).1 (inside k).2 hr
  -- the shares that are missing
  have e0 : ∀ k, 0 ≤ 1 - stepped c k / t' := fun k => sub_nonneg.mpr ((div_le_one h0).mpr (inside k).2)
  have fall : ∀ k (q : ℝ), q ≤ 1 → 1 - stepped c k / t' ≤ q → 1 - stepped c (k + 1) / t' ≤ q ^ 2 / (2 - q) := by
    intro k q hq hk
    refine (next k ▸ (all k).2.2).trans ?_
    have := e0 k
    exact div_le_div₀ (sq_nonneg q) (pow_le_pow_left₀ this hk 2) (by linarith) (by linarith)
  have f0 : 1 - stepped c 0 / t' ≤ 1 / 2 := by
    have : 1 / 2 ≤ stepped c 0 / t' := by rw [le_div_iff₀ h0]; exact le_trans (by linarith) s1
    linarith
  have f1 := (fall 0 _ (by norm_num) f0).trans (show _ ≤ (1 / 6 : ℝ) by norm_num)
  have f2 := (fall 1 _ (by norm_num) f1).trans (show _ ≤ (1 / 66 : ℝ) by norm_num)
  have f3 := (fall 2 _ (by norm_num) f2).trans (show _ ≤ (1 / 8646 : ℝ) by norm_num)
  have f4 := (fall 3 _ (by norm_num) f3).trans (show _ ≤ (1 / 149497986 : ℝ) by norm_num)
  have f5 := (fall 4 _ (by norm_num) f4).trans (show _ ≤ (2.3e-17 : ℝ) by norm_num)
  exact ⟨s1, fun k => ⟨by rw [next]; exact (all k).1, (inside k).2, by rw [next]; exact (all k).2.2⟩, f0, f1, f2, f3, f4, f5⟩

/-- **Five steps, for a sample.** The ages are not all the same, and `(alpha, beta)` is the Weibull with their mean `m` and their variance `v`. Then `1 / t_5` is `beta` to within
`1e-16` of itself, where `t_5` comes of five steps for `c = log (1 + v / m ^ 2)`. -/
theorem five_steps_sample {rows : List Row} (h : OnlyFailures rows) (h2 : TwoDifferent rows) : ∃ a b, 0 < a ∧ 0 < b ∧ weibullMean a b = sampleMean rows ∧
    weibullVar a b = sampleVar rows ∧ a = sampleMean rows / Gamma (1 + 1 / b) ∧ |1 / stepped (log (1 + sampleVar rows / sampleMean rows ^ 2)) 5 - b| ≤ 1e-16 * b := by
  obtain ⟨hm, hv⟩ := sample_pos h h2
  obtain ⟨a, b, ha, hb, e1, e2⟩ := (moments_fit_iff h).2.mpr h2
  have hb' := one_div_pos.mpr hb
  have g1 : 0 < Gamma (1 + 1 / b) := Gamma_pos_of_pos (by linarith)
  have g2 : 0 < Gamma (1 + 2 * (1 / b)) := Gamma_pos_of_pos (by linarith)
  have m1 := weibull_mean_eq ha hb
  have v1 := weibull_var_eq ha hb
  have hc : 0 < log (1 + sampleVar rows / sampleMean rows ^ 2) := log_pos (by have := div_pos hv (pow_pos hm 2); linarith)
  obtain ⟨t', ⟨⟨t0, ht⟩, -, hall, -, -, -, -, -, h5⟩, honly⟩ := five_steps hc
  -- `1 / beta` is the root
  have root : logRatio (1 / b) = log (1 + sampleVar rows / sampleMean rows ^ 2) := by
    rw [← e1, ← e2, m1, v1, logRatio, ← log_rpow g1, ← log_div g2.ne' (by positivity)]
    congr 1
    rw [rpow_two]; field_simp; ring
  have et : 1 / b = t' := logRatio_mono.injOn (mem_Ici.mpr hb'.le) (mem_Ici.mpr t0.le) (root.trans ht.symm)
  refine ⟨a, b, ha, hb, e1, e2, by rw [← e1, m1]; field_simp, ?_⟩
  set s := stepped (log (1 + sampleVar rows / sampleMean rows ^ 2)) 5
  have h6 : s ≤ t' := (hall 5).2.1
  have eb : b = 1 / t' := by rw [← et, one_div_one_div]
  have h7 : (1 - 2.3e-17) * t' ≤ s := by
    have : 1 - 2.3e-17 ≤ s / t' := by linarith
    rwa [le_div_iff₀ t0] at this
  have s0 : 0 < s := lt_of_lt_of_le (by positivity) h7
  rw [eb, abs_of_nonneg (sub_nonneg.mpr (one_div_le_one_div_of_le s0 h6)), show 1 / s - 1 / t' = (t' - s) / (s * t') by field_simp, div_le_iff₀ (by positivity)]
  have e6 : 1e-16 * (1 / t') * (s * t') = 1e-16 * s := by field_simp
  rw [e6]
  nlinarith

end Surpyval.MeasureFiveSteps

#print axioms Surpyval.MeasureFiveSteps.logRatio_convex
#print axioms Surpyval.MeasureFiveSteps.root_concave
#print axioms Surpyval.MeasureFiveSteps.one_step
#print axioms Surpyval.MeasureFiveSteps.five_steps
#print axioms Surpyval.MeasureFiveSteps.five_steps_sample
