import SurpyvalProofs.Plotting

/-!
# Probability plots with an offset: the fit in hand is the best one

Theorem 3 of `docs/proofs/other_measures.rst` and what follows it there, on `how="MPP"` with `offset=True`. The offset is the one at which the logs of the ages from there on have the
highest correlation with the plotting positions (`offsetCorr`), among those below `E`, the earliest age by which some unit is known to have failed. The plotted points are any that rise
(`Rises`): two or more ages, ties, units still running, and any positions that do not fall with the age.

With `m` an age after `E` and `s = 1 / (m - offset)` the offsets below `E` are the `s` from 0 to `1 / (m - E)`, and up to a shift and a stretch, which a correlation does not see, the logs
are `paperAge s` of the ages less `m`. At `s = 0` these are the ages themselves.

* `offset_piece_ceiling`, `ages_piece_ceiling`: a ceiling on the correlation over a piece of `s` (Theorem 3), worked out from the two ends of the piece alone, in the steps of the package:
  the highest cosine along the straight line between the ends by its formula (`segTop`), the least length of that line (`segLeast`), and how far from the line the plot can be.
* `offset_last_ceiling`: the ceiling on the last piece, up to the first plotted age, where the log of the first age has no last value.
* `Settled`, `offset_ceiling_of_pieces`, `offset_ceiling_of_cuts`, `offset_fit_within`: with pieces that cover all offsets and ceilings of `c` at most, no offset is above `c`.
* `offset_fit_proven_first`, `offset_fit_proven_before`: then there is a best offset, and the fit is within `eps` of it, where the package says so.
* `first_piece_falls`, `offset_none`: when the package says that there is no best offset.

What is not here: the rounding of the numbers. `turnedCos_le` says that a ceiling stays one if it is worked out with numbers on the safe side of the exact ones.
-/

open Real Set Filter Topology Finset

namespace Surpyval

variable {ι : Type*}

/-! ## The scale of the plot, over the offsets -/

/-- An age `d` after the age `m`, on the scale of the offset with `s = 1 / (m - offset)`: `log (1 + s d) / s`, and `d` itself at `s = 0`. -/
noncomputable def paperAge (s d : ℝ) : ℝ := if s = 0 then d else log (1 + s * d) / s

/-- Its slope in `s`. -/
noncomputable def paperSlope (s d : ℝ) : ℝ := if s = 0 then -(d ^ 2) / 2 else (s * d / (1 + s * d) - log (1 + s * d)) / s ^ 2

section Paper

variable {s s0 s1 d w : ℝ}

lemma paper_pos (h : 0 < 1 + s * d) (hw : w ∈ Set.Icc (0:ℝ) 1) : 0 < 1 + s * d * w := by
  obtain ⟨h0, h1⟩ := hw
  rcases h1.lt_or_eq with h1 | h1
  · have := mul_nonneg h0 h.le; linarith
  · rw [h1, mul_one]; exact h

lemma paper_pos_mem (h0 : 0 ≤ s0) (h01 : s0 ≤ s) (h1 : s ≤ s1) (h : 0 < 1 + s1 * d) : 0 < 1 + s * d := by
  rcases le_or_gt 0 d with hd | hd
  · have := mul_nonneg (h0.trans h01) hd; linarith
  · nlinarith

lemma paper_int {f : ℝ → ℝ} (h : 0 < 1 + s * d) (hf : Continuous f) (n : ℕ) : IntervalIntegrable (fun w => f w / (1 + s * d * w) ^ n) MeasureTheory.volume 0 1 := by
  refine ContinuousOn.intervalIntegrable ?_
  rw [Set.uIcc_of_le zero_le_one]
  exact hf.continuousOn.div (by fun_prop) fun w hw => (pow_pos (paper_pos h hw) n).ne'

/-- The value as a sum over the way from the middle age. -/
lemma paperAge_eq (h : 0 < 1 + s * d) : paperAge s d = ∫ w in (0:ℝ)..1, d / (1 + s * d * w) ^ 1 := by
  have int := paper_int h (continuous_const (y := d)) 1
  unfold paperAge
  split_ifs with hs
  · subst hs; simp
  · rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun w => log (1 + s * d * w) / s) (fun w hw => ?_) int]
    · simp
    · rw [Set.uIcc_of_le zero_le_one] at hw
      have p := (paper_pos h hw).ne'
      have := ((((hasDerivAt_id w).const_mul (s * d)).const_add 1).log p).div_const s
      refine this.congr_deriv ?_
      simp only [id]; field_simp

lemma paperSlope_eq (h : 0 < 1 + s * d) : paperSlope s d = ∫ w in (0:ℝ)..1, -(d ^ 2 * w) / (1 + s * d * w) ^ 2 := by
  have int := paper_int (f := fun w => -(d ^ 2 * w)) h (by fun_prop) 2
  unfold paperSlope
  split_ifs with hs
  · subst hs
    have : ∫ w in (0:ℝ)..1, -(d ^ 2 * w) / (1 + 0 * d * w) ^ 2 = ∫ w in (0:ℝ)..1, (-(d ^ 2)) * w := by congr 1; ext w; ring
    rw [this, intervalIntegral.integral_const_mul, integral_id]; ring
  · rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun w => -(log (1 + s * d * w) + (1 + s * d * w)⁻¹) / s ^ 2) (fun w hw => ?_) int]
    · have := h.ne'
      simp only [mul_one, mul_zero, add_zero, log_one]; field_simp; ring
    · rw [Set.uIcc_of_le zero_le_one] at hw
      have p := (paper_pos h hw).ne'
      have e : HasDerivAt (fun w => 1 + s * d * w) (s * d) w := (((hasDerivAt_id w).const_mul (s * d)).const_add 1).congr_deriv (by ring)
      have := (((e.log p).add (e.inv p)).neg).div_const (s ^ 2)
      refine this.congr_deriv ?_
      field_simp; ring

/-- **It falls as `s` rises.** -/
lemma paperAge_anti (h0 : 0 ≤ s0) (h01 : s0 ≤ s1) (h : 0 < 1 + s1 * d) : paperAge s1 d ≤ paperAge s0 d := by
  have p0 := paper_pos_mem (d := d) h0 le_rfl h01 h
  rw [paperAge_eq h, paperAge_eq p0]
  refine intervalIntegral.integral_mono_on zero_le_one (paper_int h continuous_const 1) (paper_int p0 continuous_const 1) fun w hw => ?_
  have a := paper_pos h hw
  have b := paper_pos p0 hw
  rw [pow_one, pow_one, div_le_div_iff₀ a b]
  have : 0 ≤ (s1 - s0) * (d ^ 2 * w) := mul_nonneg (by linarith) (mul_nonneg (sq_nonneg d) hw.1)
  linarith

/-- `1 / b` is above its tangents. -/
lemma inv_tangent {b c : ℝ} (hb : 0 < b) (hc : 0 < c) : b⁻¹ - (c - b) * (b ^ 2)⁻¹ ≤ c⁻¹ := by
  have : c⁻¹ - (b⁻¹ - (c - b) * (b ^ 2)⁻¹) = (c - b) ^ 2 / (b ^ 2 * c) := by field_simp; ring
  have : 0 ≤ (c - b) ^ 2 / (b ^ 2 * c) := by positivity
  linarith

/-- The chord of `1 / (1 + s a)`, and the slopes at the two ends. -/
lemma chord_point {a k : ℝ} (hk : k ∈ Set.Icc (0:ℝ) 1) (hs : s = s0 + k * (s1 - s0)) (p0 : 0 < 1 + s0 * a) (p1 : 0 < 1 + s1 * a) (p : 0 < 1 + s * a) :
    0 ≤ (1 - k) * (1 + s0 * a)⁻¹ + k * (1 + s1 * a)⁻¹ - (1 + s * a)⁻¹ ∧
      (1 - k) * (1 + s0 * a)⁻¹ + k * (1 + s1 * a)⁻¹ - (1 + s * a)⁻¹ ≤ (s1 - s0) / 4 * (a * ((1 + s0 * a) ^ 2)⁻¹ - a * ((1 + s1 * a) ^ 2)⁻¹) := by
  obtain ⟨k0, k1⟩ := hk
  have k1' : 0 ≤ 1 - k := by linarith
  have a1 := mul_le_mul_of_nonneg_left (inv_tangent p p0) k1'
  have a2 := mul_le_mul_of_nonneg_left (inv_tangent p p1) k0
  have b1 := mul_le_mul_of_nonneg_left (inv_tangent p0 p) k1'
  have b2 := mul_le_mul_of_nonneg_left (inv_tangent p1 p) k0
  have c1 := inv_tangent p0 p1
  have c2 := inv_tangent p1 p0
  subst hs
  set P := (1 + s0 * a)⁻¹
  set Q := (1 + s1 * a)⁻¹
  set P2 := ((1 + s0 * a) ^ 2)⁻¹
  set Q2 := ((1 + s1 * a) ^ 2)⁻¹
  constructor
  · linarith
  · have : 0 ≤ (s1 - s0) * (a * P2 - a * Q2) := by linarith
    have h4 : k * (1 - k) ≤ 1 / 4 := by nlinarith [sq_nonneg (k - 1 / 2)]
    have := mul_le_mul_of_nonneg_right h4 this
    linarith

/-- **How far the value is from the chord**: by a quarter of the piece times the change of the slope over it, at most. -/
lemma paperAge_chord {k : ℝ} (h0 : 0 ≤ s0) (h01 : s0 ≤ s1) (hk : k ∈ Set.Icc (0:ℝ) 1) (hs : s = s0 + k * (s1 - s0)) (h : 0 < 1 + s1 * d) :
    |paperAge s d - (paperAge s0 d + k * (paperAge s1 d - paperAge s0 d))| ≤ (s1 - s0) / 4 * |paperSlope s1 d - paperSlope s0 d| := by
  have hT : 0 ≤ s1 - s0 := by linarith
  have e1 : s0 ≤ s := by rw [hs]; linarith [mul_nonneg hk.1 hT]
  have e2 : s ≤ s1 := by rw [hs]; linarith [mul_nonneg (sub_nonneg.mpr hk.2) hT]
  have p0 := paper_pos_mem (d := d) h0 le_rfl h01 h
  have p := paper_pos_mem (d := d) h0 e1 e2 h
  have i0 := paper_int p0 (continuous_const (y := d)) 1
  have i1 := paper_int h (continuous_const (y := d)) 1
  have i := paper_int p (continuous_const (y := d)) 1
  have j0 := paper_int (f := fun w => -(d ^ 2 * w)) p0 (by fun_prop) 2
  have j1 := paper_int (f := fun w => -(d ^ 2 * w)) h (by fun_prop) 2
  -- the distance, and the change of the slope, as sums
  have E : (1 - k) * paperAge s0 d + k * paperAge s1 d - paperAge s d =
      ∫ w in (0:ℝ)..1, ((1 - k) * (d / (1 + s0 * d * w) ^ 1) + k * (d / (1 + s1 * d * w) ^ 1) - d / (1 + s * d * w) ^ 1) := by
    rw [paperAge_eq p0, paperAge_eq h, paperAge_eq p, intervalIntegral.integral_sub ((i0.const_mul _).add (i1.const_mul _)) i,
      intervalIntegral.integral_add (i0.const_mul _) (i1.const_mul _), intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
  have F : (s1 - s0) / 4 * (paperSlope s1 d - paperSlope s0 d) =
      ∫ w in (0:ℝ)..1, (s1 - s0) / 4 * (-(d ^ 2 * w) / (1 + s1 * d * w) ^ 2 - -(d ^ 2 * w) / (1 + s0 * d * w) ^ 2) := by
    rw [paperSlope_eq p0, paperSlope_eq h, intervalIntegral.integral_const_mul, intervalIntegral.integral_sub j1 j0]
  have I1 := ((i0.const_mul (1 - k)).add (i1.const_mul k)).sub i
  have I2 := (j1.sub j0).const_mul ((s1 - s0) / 4)
  have pt : ∀ w ∈ Set.Icc (0:ℝ) 1, _ := fun w hw => chord_point (s := s) (s0 := s0) (s1 := s1) (a := d * w) hk hs (by have := paper_pos p0 hw; linarith)
    (by have := paper_pos h hw; linarith) (by have := paper_pos p hw; linarith)
  have form : ∀ w, (1 - k) * (d / (1 + s0 * d * w) ^ 1) + k * (d / (1 + s1 * d * w) ^ 1) - d / (1 + s * d * w) ^ 1 =
      d * ((1 - k) * (1 + s0 * (d * w))⁻¹ + k * (1 + s1 * (d * w))⁻¹ - (1 + s * (d * w))⁻¹) := fun w => by
    simp only [pow_one, div_eq_mul_inv, ← mul_assoc]; ring
  have form2 : ∀ w, (s1 - s0) / 4 * (-(d ^ 2 * w) / (1 + s1 * d * w) ^ 2 - -(d ^ 2 * w) / (1 + s0 * d * w) ^ 2) =
      d * ((s1 - s0) / 4 * (d * w * ((1 + s0 * (d * w)) ^ 2)⁻¹ - d * w * ((1 + s1 * (d * w)) ^ 2)⁻¹)) := fun w => by
    simp only [div_eq_mul_inv, ← mul_assoc]; ring
  have eq : paperAge s d - (paperAge s0 d + k * (paperAge s1 d - paperAge s0 d)) = -((1 - k) * paperAge s0 d + k * paperAge s1 d - paperAge s d) := by ring
  rw [eq, abs_neg, ← abs_of_nonneg (show 0 ≤ (s1 - s0) / 4 by linarith), ← abs_mul]
  rcases le_total 0 d with hd | hd
  · have a1 : 0 ≤ (1 - k) * paperAge s0 d + k * paperAge s1 d - paperAge s d := by
      rw [E]; exact intervalIntegral.integral_nonneg zero_le_one fun w hw => by rw [form]; exact mul_nonneg hd (pt w hw).1
    have a2 : (1 - k) * paperAge s0 d + k * paperAge s1 d - paperAge s d ≤ (s1 - s0) / 4 * (paperSlope s1 d - paperSlope s0 d) := by
      rw [E, F]; exact intervalIntegral.integral_mono_on zero_le_one I1 I2 fun w hw => by rw [form, form2]; exact mul_le_mul_of_nonneg_left (pt w hw).2 hd
    rw [abs_of_nonneg a1]; exact a2.trans (le_abs_self _)
  · have a1 : (1 - k) * paperAge s0 d + k * paperAge s1 d - paperAge s d ≤ 0 := by
      rw [E, ← neg_nonneg, ← intervalIntegral.integral_neg]
      exact intervalIntegral.integral_nonneg zero_le_one fun w hw => by rw [form, neg_nonneg]; exact mul_nonpos_of_nonpos_of_nonneg hd (pt w hw).1
    have a2 : (s1 - s0) / 4 * (paperSlope s1 d - paperSlope s0 d) ≤ (1 - k) * paperAge s0 d + k * paperAge s1 d - paperAge s d := by
      rw [E, F]; exact intervalIntegral.integral_mono_on zero_le_one I2 I1 fun w hw => by rw [form, form2]; exact mul_le_mul_of_nonpos_left (pt w hw).2 hd
    rw [abs_of_nonpos a1]; exact (neg_le_neg a2).trans (neg_le_abs _)

end Paper

section Paper

variable {s s0 s1 d w : ℝ}

/-- The slope goes one way: up at ages after the middle one, down at those before it. -/
lemma paperSlope_oneWay (h0 : 0 ≤ s0) (h01 : s0 ≤ s1) (h : 0 < 1 + s1 * d) :
    (0 ≤ d → paperSlope s0 d ≤ paperSlope s1 d) ∧ (d ≤ 0 → paperSlope s1 d ≤ paperSlope s0 d) := by
  have p0 := paper_pos_mem (d := d) h0 le_rfl h01 h
  have j0 := paper_int (f := fun w => -(d ^ 2 * w)) p0 (by fun_prop) 2
  have j1 := paper_int (f := fun w => -(d ^ 2 * w)) h (by fun_prop) 2
  rw [paperSlope_eq p0, paperSlope_eq h]
  constructor
  · intro hd
    refine intervalIntegral.integral_mono_on zero_le_one j0 j1 fun w hw => ?_
    have a := paper_pos p0 hw
    have m : 1 + s0 * d * w ≤ 1 + s1 * d * w := by linarith [mul_le_mul_of_nonneg_right h01 (mul_nonneg hd hw.1)]
    rw [neg_div, neg_div, neg_le_neg_iff]
    exact div_le_div_of_nonneg_left (mul_nonneg (sq_nonneg d) hw.1) (pow_pos a 2) (pow_le_pow_left₀ a.le m 2)
  · intro hd
    refine intervalIntegral.integral_mono_on zero_le_one j1 j0 fun w hw => ?_
    have a := paper_pos h hw
    have m : 1 + s1 * d * w ≤ 1 + s0 * d * w := by linarith [mul_le_mul_of_nonneg_right h01 (mul_nonneg (neg_nonneg.mpr hd) hw.1)]
    rw [neg_div, neg_div, neg_le_neg_iff]
    exact div_le_div_of_nonneg_left (mul_nonneg (sq_nonneg d) hw.1) (pow_pos a 2) (pow_le_pow_left₀ a.le m 2)

/-- Inside a piece the value has moved by no more than over all of it, -/
lemma paperAge_move (h0 : 0 ≤ s0) (h1 : s0 ≤ s) (h2 : s ≤ s1) (h : 0 < 1 + s1 * d) : |paperAge s d - paperAge s0 d| ≤ |paperAge s1 d - paperAge s0 d| := by
  have a := paperAge_anti h0 h1 (paper_pos_mem h0 h1 h2 h)
  have b := paperAge_anti (h0.trans h1) h2 h
  rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith

/-- and so has the slope. -/
lemma paperSlope_move (h0 : 0 ≤ s0) (h1 : s0 ≤ s) (h2 : s ≤ s1) (h : 0 < 1 + s1 * d) :
    |paperSlope s d - paperSlope s0 d| ≤ |paperSlope s1 d - paperSlope s0 d| := by
  have a := paperSlope_oneWay h0 h1 (paper_pos_mem h0 h1 h2 h)
  have b := paperSlope_oneWay (h0.trans h1) h2 h
  rcases le_total 0 d with hd | hd
  · have := a.1 hd; have := b.1 hd
    rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith
  · have := a.2 hd; have := b.2 hd
    rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith

lemma paperAge_deriv (hs : 0 < s) (h : 0 < 1 + s * d) : HasDerivAt (fun s => paperAge s d) (paperSlope s d) s := by
  have e : HasDerivAt (fun s => 1 + s * d) d s := (((hasDerivAt_id s).mul_const d).const_add 1).congr_deriv (one_mul d)
  have k := (e.log h.ne').div (hasDerivAt_id s) hs.ne'
  have k2 : HasDerivAt (fun s => log (1 + s * d) / s) (paperSlope s d) s := by
    refine k.congr_deriv ?_
    unfold paperSlope
    rw [ite_eq_right hs.ne']
    simp only [id]; field_simp
  refine k2.congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds hs] with t ht
  unfold paperAge; rw [ite_eq_right (ne_of_gt ht)]

end Paper

/-! ## The angle -/

section Angle

open InnerProductGeometry RealInnerProductSpace

/-- A vector of a length of `least` or more that is moved by `off` at most, less than `least`, turns by at most `arcsin (off / least)`. -/
lemma turn_le {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {w z : V} {off least : ℝ} (h1 : ‖z - w‖ ≤ off) (h2 : off < least) (h3 : least ≤ ‖w‖) :
    angle w z ≤ arcsin (off / least) := by
  have o0 : 0 ≤ off := (norm_nonneg _).trans h1
  have l0 : 0 < least := o0.trans_lt h2
  have w0 : 0 < ‖w‖ := l0.trans_le h3
  have z0 : 0 < ‖z‖ := by
    have : ‖w‖ ≤ ‖z‖ + ‖z - w‖ := by
      have := norm_sub_le z (z - w); rwa [sub_sub_cancel] at this
    linarith
  have sq := norm_sub_sq_real z w
  have b : ‖z - w‖ ^ 2 ≤ off ^ 2 := pow_le_pow_left₀ (norm_nonneg _) h1 2
  set t := off / least with ht
  have t0 : 0 ≤ t := div_nonneg o0 l0.le
  have t1 : t ≤ 1 := (div_le_one l0).mpr h2.le
  have eo : off = t * least := by rw [ht]; field_simp
  have u0 : 0 ≤ 1 - t ^ 2 := by nlinarith
  have r2 := sq_sqrt u0
  have r0 := sqrt_nonneg (1 - t ^ 2)
  set c := √(1 - t ^ 2)
  -- the cosine of the turn
  have key : c * (‖z‖ * ‖w‖) ≤ ⟪z, w⟫ := by
    have o2 : off ^ 2 ≤ t ^ 2 * ‖w‖ ^ 2 := by
      rw [eo, mul_pow]; exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ l0.le h3 2) (sq_nonneg t)
    nlinarith [sq_nonneg (‖z‖ - c * ‖w‖)]
  have cos : c ≤ Real.cos (angle w z) := by
    rw [cos_angle, le_div_iff₀ (by positivity), real_inner_comm]; linarith
  have a1 : angle w z = arccos (Real.cos (angle w z)) := (arccos_cos (angle_nonneg _ _) (angle_le_pi _ _)).symm
  rw [a1]
  refine (arccos_le_arccos cos).trans ?_
  rw [arcsin_eq_arccos t0]

/-- **The ceiling, for vectors.** -/
lemma cos_turned {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {w z v : V} {off least top : ℝ} (h1 : ‖z - w‖ ≤ off) (h2 : off < least)
    (h3 : least ≤ ‖w‖) (h4 : ⟪w, v⟫ / (‖w‖ * ‖v‖) ≤ top) : ⟪z, v⟫ / (‖z‖ * ‖v‖) ≤ Real.cos (max (arccos top - arcsin (off / least)) 0) := by
  have a := turn_le h1 h2 h3
  have b := angle_le_angle_add_angle w z v
  have c : arccos top ≤ angle w v := by
    rw [← arccos_cos (angle_nonneg w v) (angle_le_pi w v), cos_angle]; exact arccos_le_arccos h4
  rw [← cos_angle]
  exact Real.cos_le_cos_of_nonneg_of_le_pi (le_max_right _ _) (angle_le_pi _ _) (max_le (by linarith) (angle_nonneg _ _))

end Angle

section Dev

open RealInnerProductSpace

/-- The deviations from the mean, as a vector. -/
noncomputable def devVec (S : Finset ι) (f : ι → ℝ) : EuclideanSpace ℝ S := WithLp.toLp 2 fun i => f i - avg S f

variable {S : Finset ι} {f g h : ι → ℝ}

lemma devVec_inner (f g : ι → ℝ) : ⟪devVec S f, devVec S g⟫ = cov S f g := by
  unfold devVec cov
  rw [PiLp.inner_apply]
  simp only [RCLike.inner_apply, conj_trivial]
  rw [← sum_coe_sort S fun i => (f i - avg S f) * (g i - avg S g)]
  exact sum_congr rfl fun i _ => mul_comm _ _

lemma devVec_norm (f : ι → ℝ) : ‖devVec S f‖ = √(cov S f f) := by
  rw [← devVec_inner, real_inner_self_eq_norm_sq, sqrt_sq (norm_nonneg _)]

lemma corr_eq_cos (f g : ι → ℝ) : corr S f g = ⟪devVec S f, devVec S g⟫ / (‖devVec S f‖ * ‖devVec S g‖) := by
  rw [devVec_inner, devVec_norm, devVec_norm]; rfl

lemma avg_sub (f g : ι → ℝ) : avg S (fun i => f i - g i) = avg S f - avg S g := by unfold avg; rw [sum_sub_distrib, sub_div]

lemma devVec_sub (f g : ι → ℝ) : devVec S f - devVec S g = devVec S fun i => f i - g i := by
  ext i; simp only [devVec, avg_sub, PiLp.sub_apply]; ring

/-- To take the mean away does not lengthen. -/
lemma cov_self_le (hS : S.Nonempty) (f : ι → ℝ) : cov S f f ≤ ∑ i ∈ S, f i ^ 2 := by
  have hn : (0:ℝ) < #S := by exact_mod_cast hS.card_pos
  have k := sum_avg hS f
  have : cov S f f = ∑ i ∈ S, f i ^ 2 - #S * avg S f ^ 2 := by
    rw [cov_right hS]
    have : ∀ i ∈ S, (f i - avg S f) * f i = f i ^ 2 - avg S f * f i := fun i _ => by ring
    rw [sum_congr rfl this, sum_sub_distrib, ← mul_sum, k]; ring
  rw [this]; have : 0 ≤ (#S : ℝ) * avg S f ^ 2 := by positivity
  linarith

/-- The plain length: no mean is taken away. -/
noncomputable def plainLength (S : Finset ι) (R : ι → ℝ) : ℝ := √(∑ i ∈ S, R i ^ 2)

lemma devVec_near (hS : S.Nonempty) {R : ι → ℝ} (hR : ∀ i ∈ S, |f i - g i| ≤ R i) : ‖devVec S f - devVec S g‖ ≤ plainLength S R := by
  rw [devVec_sub, devVec_norm]
  refine sqrt_le_sqrt ((cov_self_le hS _).trans (sum_le_sum fun i hi => ?_))
  rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hR i hi) 2

end Dev

/-! ## Along a straight line -/

/-- The cosine of the angle between `Y` and `A + k B`: `p` and `b` are the products of `A` and `B` with `Y / |Y|`, and `q`, `r` and `t` those of `A` with `A`, `A` with `B` and
`B` with `B`, all about their means. -/
noncomputable def lineCos (p b q r t k : ℝ) : ℝ := (p + k * b) / √(q + 2 * k * r + k ^ 2 * t)

/-- The place where its slope is 0. -/
noncomputable def lineTurn (p b q r t : ℝ) : ℝ := (p * r - b * q) / (b * r - p * t)

/-- The highest cosine for `k` from 0 to 1. -/
noncomputable def segTop (p b q r t : ℝ) : ℝ :=
  max (max (lineCos p b q r t 0) (lineCos p b q r t 1)) (lineCos p b q r t (min (max (lineTurn p b q r t) 0) 1))

/-- The highest cosine for all `k` from 0 on. -/
noncomputable def rayTop (p b q r t : ℝ) : ℝ := max (max (lineCos p b q r t 0) (b / √t)) (lineCos p b q r t (max (lineTurn p b q r t) 0))

/-- The least length of `A + k B` for `k` from 0 to 1, -/
noncomputable def segLeast (q r t : ℝ) : ℝ := √(q + 2 * min (max (-r / t) 0) 1 * r + min (max (-r / t) 0) 1 ^ 2 * t)

/-- and for all `k` from 0 on. -/
noncomputable def rayLeast (q r t : ℝ) : ℝ := √(q + 2 * max (-r / t) 0 * r + max (-r / t) 0 ^ 2 * t)

section Line

variable {p b q r t k k0 k1 : ℝ}

/-- The slope of the cosine has the sign of `(b q - p r) + k (b r - p t)`. -/
lemma lineCos_deriv (h : 0 < q + 2 * k * r + k ^ 2 * t) :
    HasDerivAt (lineCos p b q r t) ((b * q - p * r + k * (b * r - p * t)) / (√(q + 2 * k * r + k ^ 2 * t) * (q + 2 * k * r + k ^ 2 * t))) k := by
  have d1 : HasDerivAt (fun k => p + k * b) b k := (((hasDerivAt_id k).mul_const b).const_add p).congr_deriv (one_mul b)
  have d2 : HasDerivAt (fun k => q + 2 * k * r + k ^ 2 * t) (2 * r + 2 * k * t) k := by
    have a := (((hasDerivAt_id k).const_mul 2).mul_const r).const_add q
    have b := ((hasDerivAt_id k).pow 2).mul_const t
    exact (a.add b).congr_deriv (by simp only [id]; ring)
  have s0 := sqrt_pos.mpr h
  refine (d1.div (d2.sqrt h.ne') s0.ne').congr_deriv ?_
  have e := sq_sqrt h.le
  set s := √(q + 2 * k * r + k ^ 2 * t)
  rw [← e]
  field_simp
  rw [e]; ring

lemma lineCos_mono (hk : k0 ≤ k1) (hQ : ∀ k ∈ Set.Icc k0 k1, 0 < q + 2 * k * r + k ^ 2 * t) (hL : ∀ k ∈ Set.Icc k0 k1, 0 ≤ b * q - p * r + k * (b * r - p * t)) :
    lineCos p b q r t k0 ≤ lineCos p b q r t k1 := by
  refine monotoneOn_of_deriv_nonneg (convex_Icc k0 k1) (fun k hk => (lineCos_deriv (hQ k hk)).continuousAt.continuousWithinAt)
    (fun k hk => (lineCos_deriv (hQ k (interior_subset hk))).differentiableAt.differentiableWithinAt) (fun k hk => ?_) (left_mem_Icc.mpr hk) (right_mem_Icc.mpr hk) hk
  have hk := interior_subset hk
  rw [(lineCos_deriv (hQ k hk)).deriv]
  have := hQ k hk
  exact div_nonneg (hL k hk) (by positivity)

lemma lineCos_anti (hk : k0 ≤ k1) (hQ : ∀ k ∈ Set.Icc k0 k1, 0 < q + 2 * k * r + k ^ 2 * t) (hL : ∀ k ∈ Set.Icc k0 k1, b * q - p * r + k * (b * r - p * t) ≤ 0) :
    lineCos p b q r t k1 ≤ lineCos p b q r t k0 := by
  have := lineCos_mono (p := -p) (b := -b) hk hQ fun k hk => by linarith [hL k hk]
  have e : ∀ k, lineCos (-p) (-b) q r t k = -lineCos p b q r t k := fun k => by unfold lineCos; rw [← neg_div]; congr 1; ring
  rw [e, e] at this; linarith

/-- To the left of the turn the cosine rises, and to the right it falls, where the numerator of the slope falls. -/
lemma turn_sign (h : b * r - p * t < 0) (k : ℝ) :
    (k ≤ lineTurn p b q r t → 0 ≤ b * q - p * r + k * (b * r - p * t)) ∧ (lineTurn p b q r t ≤ k → b * q - p * r + k * (b * r - p * t) ≤ 0) := by
  have e : lineTurn p b q r t * (b * r - p * t) = p * r - b * q := by unfold lineTurn; exact div_mul_cancel₀ _ h.ne
  constructor
  · intro hk; have := mul_le_mul_of_nonpos_right hk h.le; linarith
  · intro hk; have := mul_le_mul_of_nonpos_right hk h.le; linarith

/-- **The highest cosine on a stretch of the line** is at one of its ends or at the turn. -/
lemma lineCos_le_seg (hQ : ∀ k ∈ Set.Icc (0:ℝ) 1, 0 < q + 2 * k * r + k ^ 2 * t) (hk : k ∈ Set.Icc (0:ℝ) 1) : lineCos p b q r t k ≤ segTop p b q r t := by
  obtain ⟨h0, h1⟩ := hk
  unfold segTop
  rcases lt_or_ge (b * r - p * t) 0 with hb | hb
  · refine le_trans ?_ (le_max_right _ _)
    have sg := turn_sign (q := q) hb
    set T := lineTurn p b q r t
    have t0 : 0 ≤ min (max T 0) 1 := le_min (le_max_right _ _) zero_le_one
    have t1 : min (max T 0) 1 ≤ 1 := min_le_right _ _
    rcases le_total k (min (max T 0) 1) with hle | hle
    · rcases le_total T 0 with hT | hT
      · have : min (max T 0) 1 = 0 := by rw [max_eq_right hT, min_eq_left zero_le_one]
        rw [this] at hle ⊢; rw [le_antisymm hle h0]
      · exact lineCos_mono hle (fun j hj => hQ j ⟨h0.trans hj.1, hj.2.trans t1⟩) fun j hj => (sg j).1 (hj.2.trans ((min_le_left _ _).trans (max_eq_left hT).le))
    · rcases le_total 1 T with hT | hT
      · have : min (max T 0) 1 = 1 := min_eq_right (hT.trans (le_max_left _ _))
        rw [this] at hle ⊢; rw [le_antisymm h1 hle]
      · refine lineCos_anti hle (fun j hj => hQ j ⟨t0.trans hj.1, hj.2.trans h1⟩) fun j hj => (sg j).2 (le_trans ?_ hj.1)
        exact le_min (le_max_left _ _) hT
  · refine le_trans ?_ (le_max_left _ _)
    rcases le_total (b * q - p * r + k * (b * r - p * t)) 0 with hL | hL
    · refine le_trans (lineCos_anti h0 (fun j hj => hQ j ⟨hj.1, hj.2.trans h1⟩) fun j hj => ?_) (le_max_left _ _)
      linarith [mul_le_mul_of_nonneg_right hj.2 hb]
    · refine le_trans (lineCos_mono h1 (fun j hj => hQ j ⟨h0.trans hj.1, hj.2⟩) fun j hj => ?_) (le_max_right _ _)
      linarith [mul_le_mul_of_nonneg_right hj.1 hb]

lemma tendsto_lineCos (ht : 0 < t) : Tendsto (lineCos p b q r t) atTop (𝓝 (b / √t)) := by
  have i := tendsto_inv_atTop_zero (𝕜 := ℝ)
  have n : Tendsto (fun k : ℝ => p * k⁻¹ + b) atTop (𝓝 b) := by simpa using (i.const_mul p).add_const b
  have d : Tendsto (fun k : ℝ => q * k⁻¹ ^ 2 + 2 * r * k⁻¹ + t) atTop (𝓝 t) := by
    simpa using (((i.pow 2).const_mul q).add (i.const_mul (2 * r))).add_const t
  refine (n.div d.sqrt (sqrt_pos.mpr ht).ne').congr' ?_
  filter_upwards [eventually_gt_atTop 0] with k hk
  have e : q + 2 * k * r + k ^ 2 * t = k ^ 2 * (q * k⁻¹ ^ 2 + 2 * r * k⁻¹ + t) := by field_simp
  unfold lineCos
  rw [Pi.div_apply, e, sqrt_mul (sq_nonneg k), sqrt_sq hk.le, show p + k * b = k * (p * k⁻¹ + b) by field_simp, mul_div_mul_left _ _ hk.ne']

/-- **The highest cosine on the line from `A` on for ever** is at its start, at the turn, or that of its direction. -/
lemma lineCos_le_ray (ht : 0 < t) (hQ : ∀ k, 0 ≤ k → 0 < q + 2 * k * r + k ^ 2 * t) (h0 : 0 ≤ k) : lineCos p b q r t k ≤ rayTop p b q r t := by
  unfold rayTop
  rcases lt_or_ge (b * r - p * t) 0 with hb | hb
  · refine le_trans ?_ (le_max_right _ _)
    have sg := turn_sign (q := q) hb
    set T := lineTurn p b q r t
    rcases le_total k (max T 0) with hle | hle
    · rcases le_total T 0 with hT | hT
      · rw [max_eq_right hT] at hle ⊢; rw [le_antisymm hle h0]
      · exact lineCos_mono hle (fun j hj => hQ j (h0.trans hj.1)) fun j hj => (sg j).1 (hj.2.trans (max_eq_left hT).le)
    · exact lineCos_anti hle (fun j hj => hQ j ((le_max_right _ _).trans hj.1)) fun j hj => (sg j).2 ((le_max_left _ _).trans hj.1)
  · refine le_trans ?_ (le_max_left _ _)
    rcases le_total (b * q - p * r + k * (b * r - p * t)) 0 with hL | hL
    · refine le_trans (lineCos_anti h0 (fun j hj => hQ j hj.1) fun j hj => ?_) (le_max_left _ _)
      linarith [mul_le_mul_of_nonneg_right hj.2 hb]
    · refine le_trans (ge_of_tendsto (tendsto_lineCos (p := p) (q := q) (r := r) ht) ?_) (le_max_right _ _)
      filter_upwards [eventually_ge_atTop k] with l hl
      refine lineCos_mono hl (fun j hj => hQ j (h0.trans hj.1)) fun j hj => ?_
      linarith [mul_le_mul_of_nonneg_right hj.1 hb]

/-- **The least length on a stretch of the line** is at the point nearest to the start of the plane, or at the end nearer to it. -/
lemma segLeast_le (ht : 0 ≤ t) (h0t : t = 0 → r = 0) (hk : k ∈ Set.Icc (0:ℝ) 1) : segLeast q r t ≤ √(q + 2 * k * r + k ^ 2 * t) := by
  obtain ⟨h0, h1⟩ := hk
  refine sqrt_le_sqrt ?_
  rcases ht.eq_or_lt with h | h
  · rw [← h, h0t h.symm]; simp
  have e : -r / t * t = -r := div_mul_cancel₀ _ h.ne'
  set n := -r / t
  rcases le_total n 0 with a | a
  · rw [max_eq_right a, min_eq_left zero_le_one]
    have r0 : 0 ≤ r := by linarith [mul_nonneg (neg_nonneg.mpr a) h.le]
    have := mul_nonneg h0 r0; have := mul_nonneg (sq_nonneg k) h.le
    linarith
  · rw [max_eq_left a]
    have er : r = -(n * t) := by linarith
    rcases le_total n 1 with c | c
    · rw [min_eq_left c, er]; linarith [mul_nonneg (sq_nonneg (k - n)) h.le]
    · rw [min_eq_right c, er]
      have := mul_nonneg (mul_nonneg (sub_nonneg.mpr h1) (show 0 ≤ (n - 1) + (n - k) by linarith)) h.le
      linarith

lemma rayLeast_le (h : 0 < t) (h0 : 0 ≤ k) : rayLeast q r t ≤ √(q + 2 * k * r + k ^ 2 * t) := by
  refine sqrt_le_sqrt ?_
  have e : -r / t * t = -r := div_mul_cancel₀ _ h.ne'
  set n := -r / t
  rcases le_total n 0 with a | a
  · rw [max_eq_right a]
    have r0 : 0 ≤ r := by linarith [mul_nonneg (neg_nonneg.mpr a) h.le]
    have := mul_nonneg h0 r0; have := mul_nonneg (sq_nonneg k) h.le
    linarith
  · rw [max_eq_left a, show r = -(n * t) by linarith]; linarith [mul_nonneg (sq_nonneg (k - n)) h.le]

end Line

/-! ## The ceilings -/

/-- The ceiling, from the highest cosine on the line (`top`), its least length (`least`) and the most that the plot can be away from it (`off`). -/
noncomputable def turnedCos (top least off : ℝ) : ℝ := if off < least then cos (max (arccos top - arcsin (off / least)) 0) else 1

/-- The ceiling for the plots within `R`, element by element, of `A + k B` with `k` from 0 to 1. -/
noncomputable def segCeiling (S : Finset ι) (Y A B R : ι → ℝ) : ℝ :=
  turnedCos (segTop (cov S A Y / √(cov S Y Y)) (cov S B Y / √(cov S Y Y)) (cov S A A) (cov S A B) (cov S B B)) (segLeast (cov S A A) (cov S A B) (cov S B B))
    (plainLength S R)

/-- And with any `k` from 0 on. -/
noncomputable def rayCeiling (S : Finset ι) (Y A B R : ι → ℝ) : ℝ :=
  turnedCos (rayTop (cov S A Y / √(cov S Y Y)) (cov S B Y / √(cov S Y Y)) (cov S A A) (cov S A B) (cov S B B)) (rayLeast (cov S A A) (cov S A B) (cov S B B))
    (plainLength S R)

/-- **The ceiling on a piece** from `s0` to `s1`, with `s = 1 / (m - offset)`. -/
noncomputable def pieceCeiling (S : Finset ι) (x Y : ι → ℝ) (m s0 s1 : ℝ) : ℝ :=
  segCeiling S Y (fun i => paperAge s0 (x i - m)) (fun i => paperAge s1 (x i - m) - paperAge s0 (x i - m))
    fun i => (s1 - s0) / 4 * |paperSlope s1 (x i - m) - paperSlope s0 (x i - m)|

/-- **The ceiling on the last piece**, from `s0` up to the first plotted age `E`: the line runs on for ever in the direction of the points at that age, and the others move by no more than
to their place at the end. -/
noncomputable def lastCeiling (S : Finset ι) (x Y : ι → ℝ) (m E s0 : ℝ) : ℝ := by
  classical
  exact rayCeiling S Y (fun i => paperAge s0 (x i - m)) (fun i => if x i = E then -1 else 0)
    (fun i => if x i = E then 0 else |paperAge (1 / (m - E)) (x i - m) - paperAge s0 (x i - m)|)

section Ceilings

open RealInnerProductSpace

variable {S : Finset ι} {x Y A B R u : ι → ℝ} {k m E s s0 s1 gam : ℝ}

lemma corr_le_one (f g : ι → ℝ) : corr S f g ≤ 1 := by
  rw [corr_eq_cos, ← InnerProductGeometry.cos_angle]; exact cos_le_one _

lemma cov_line (hS : S.Nonempty) (A B Y : ι → ℝ) (k : ℝ) : cov S (fun i => A i + k * B i) Y = cov S A Y + k * cov S B Y := by
  rw [cov_add hS A (fun i => k * B i), cov_smul hS]

lemma cov_line_self (hS : S.Nonempty) (A B : ι → ℝ) (k : ℝ) :
    cov S (fun i => A i + k * B i) (fun i => A i + k * B i) = cov S A A + 2 * k * cov S A B + k ^ 2 * cov S B B := by
  rw [cov_line hS, cov_comm A fun i => A i + k * B i, cov_comm B fun i => A i + k * B i, cov_line hS, cov_line hS, cov_comm B A]; ring

lemma cov_flat (h : cov S B B = 0) (A : ι → ℝ) : cov S A B = 0 := by
  have : devVec S B = 0 := by rw [← norm_eq_zero, devVec_norm, h, sqrt_zero]
  rw [← devVec_inner, this, inner_zero_right]

/-- A plot near a line has a correlation of `turnedCos` at most. -/
lemma corr_le_turned (hS : S.Nonempty) (hR : ∀ i ∈ S, |u i - (A i + k * B i)| ≤ R i) {top least : ℝ}
    (h1 : plainLength S R < least → lineCos (cov S A Y / √(cov S Y Y)) (cov S B Y / √(cov S Y Y)) (cov S A A) (cov S A B) (cov S B B) k ≤ top)
    (h2 : least ≤ √(cov S A A + 2 * k * cov S A B + k ^ 2 * cov S B B)) : corr S u Y ≤ turnedCos top least (plainLength S R) := by
  unfold turnedCos
  split_ifs with h
  · rw [corr_eq_cos]
    refine cos_turned (devVec_near (g := fun i => A i + k * B i) hS hR) h (by rwa [devVec_norm, cov_line_self hS]) ?_
    refine le_trans (le_of_eq ?_) (h1 h)
    rw [devVec_inner, devVec_norm, devVec_norm, cov_line hS, cov_line_self hS]
    unfold lineCos
    rw [mul_comm √_ √(cov S Y Y), ← div_div]; congr 1; ring
  · exact corr_le_one _ _

lemma corr_le_seg (hS : S.Nonempty) (hk : k ∈ Set.Icc (0:ℝ) 1) (hR : ∀ i ∈ S, |u i - (A i + k * B i)| ≤ R i) : corr S u Y ≤ segCeiling S Y A B R := by
  have low := fun k hk => segLeast_le (q := cov S A A) (cov_self_nonneg (S := S) B) (fun h => cov_flat h A) (k := k) hk
  refine corr_le_turned hS hR (fun h => lineCos_le_seg (fun j hj => ?_) hk) (low k hk)
  exact sqrt_pos.mp (((sqrt_nonneg _).trans_lt h).trans_le (low j hj))

lemma corr_le_ray (hS : S.Nonempty) (hB : 0 < cov S B B) (hk : 0 ≤ k) (hR : ∀ i ∈ S, |u i - (A i + k * B i)| ≤ R i) : corr S u Y ≤ rayCeiling S Y A B R := by
  have low := fun k hk => rayLeast_le (q := cov S A A) (r := cov S A B) hB (k := k) hk
  refine corr_le_turned hS hR (fun h => lineCos_le_ray hB (fun j hj => ?_) hk) (low k hk)
  exact sqrt_pos.mp (((sqrt_nonneg _).trans_lt h).trans_le (low j hj))

/-- **The plot at an offset**, by `s = 1 / (m - offset)`: up to a shift and a stretch the logs are `paperAge s`. -/
lemma offsetCorr_eq (hS : S.Nonempty) (hm : gam < m) (hg : ∀ i ∈ S, gam < x i) : offsetCorr S x Y gam = corr S (fun i => paperAge (1 / (m - gam)) (x i - m)) Y := by
  have h0 : 0 < m - gam := sub_pos.mpr hm
  have hs : 0 < 1 / (m - gam) := by positivity
  rw [← corr_shift hS hs (log (m - gam)) (fun i => paperAge (1 / (m - gam)) (x i - m)) Y]
  refine corr_congr fun i hi => ?_
  have hi := sub_pos.mpr (hg i hi)
  have e : 1 + 1 / (m - gam) * (x i - m) = (x i - gam) / (m - gam) := by field_simp; ring
  unfold paperAge
  rw [ite_eq_right hs.ne', e, mul_div_cancel₀ _ hs.ne', log_div hi.ne' h0.ne']; ring

/-- At `s = 0` it is the plot of the ages themselves. -/
lemma corr_ages (hS : S.Nonempty) (m : ℝ) : corr S (fun i => paperAge 0 (x i - m)) Y = corr S x Y := by
  rw [← corr_shift hS one_pos (-m) x Y]
  exact corr_congr fun i _ => by unfold paperAge; rw [ite_eq_left rfl]; ring

/-- **The ceiling on a piece** (Theorem 3), for the plot at any `s` of it. -/
lemma paper_le_piece (hS : S.Nonempty) (h0 : 0 ≤ s0) (h1 : s0 ≤ s) (h2 : s ≤ s1) (hx : ∀ i ∈ S, 0 < 1 + s1 * (x i - m)) :
    corr S (fun i => paperAge s (x i - m)) Y ≤ pieceCeiling S x Y m s0 s1 := by
  obtain ⟨k, hk, e⟩ : ∃ k ∈ Set.Icc (0:ℝ) 1, s = s0 + k * (s1 - s0) := by
    rcases (h1.trans h2).eq_or_lt with h | h
    · exact ⟨0, ⟨le_rfl, zero_le_one⟩, by rw [zero_mul, add_zero]; exact le_antisymm (h2.trans h.ge) h1⟩
    · have hT := sub_pos.mpr h
      exact ⟨(s - s0) / (s1 - s0), ⟨div_nonneg (by linarith) hT.le, (div_le_one hT).mpr (by linarith)⟩, by field_simp; ring⟩
  exact corr_le_seg hS hk fun i hi => paperAge_chord h0 (h1.trans h2) hk e (hx i hi)

/-- **The ceiling on a piece** (Theorem 3). Take the offsets with `1 / (m - offset)` between `s0` and `s1`, below every plotted age.
The correlation of the plot is not above `pieceCeiling`. -/
theorem offset_piece_ceiling (hS : S.Nonempty) (h0 : 0 ≤ s0) (hx : ∀ i ∈ S, 0 < 1 + s1 * (x i - m)) (hm : gam < m) (h1 : s0 ≤ 1 / (m - gam)) (h2 : 1 / (m - gam) ≤ s1) :
    offsetCorr S x Y gam ≤ pieceCeiling S x Y m s0 s1 := by
  have hp : 0 < m - gam := sub_pos.mpr hm
  refine (offsetCorr_eq hS hm fun i hi => ?_).trans_le (paper_le_piece hS h0 h1 h2 hx)
  have := paper_pos_mem h0 h1 h2 (hx i hi)
  have e : 1 + 1 / (m - gam) * (x i - m) = (x i - gam) / (m - gam) := by field_simp; ring
  rw [e] at this
  linarith [(div_pos_iff_of_pos_right hp).mp this]

/-- And neither is that with the ages themselves, on a piece from `s = 0`. -/
theorem ages_piece_ceiling (hS : S.Nonempty) (h1 : 0 ≤ s1) (hx : ∀ i ∈ S, 0 < 1 + s1 * (x i - m)) : corr S x Y ≤ pieceCeiling S x Y m 0 s1 :=
  (corr_ages hS m).symm.trans_le (paper_le_piece hS le_rfl le_rfl h1 hx)

/-- **The ceiling on the last piece, up to the first plotted age.** `E` is the first plotted age, and some plotted age is after it. Take the offsets below `E` with `1 / (m - offset)` from
`s0` on. The correlation of the plot is not above `lastCeiling`. -/
theorem offset_last_ceiling (hE : ∀ i ∈ S, E ≤ x i) (hf : ∃ i ∈ S, x i = E) (hl : ∃ i ∈ S, E < x i) (hEm : E < m) (h0 : 0 ≤ s0) (hg : gam < E)
    (h1 : s0 ≤ 1 / (m - gam)) : offsetCorr S x Y gam ≤ lastCeiling S x Y m E s0 := by
  classical
  obtain ⟨a, ha, ea⟩ := hf
  obtain ⟨b, hb, eb⟩ := hl
  have hS : S.Nonempty := ⟨a, ha⟩
  have hm : gam < m := hg.trans hEm
  have p1 : 0 < m - E := sub_pos.mpr hEm
  have p2 : 0 < m - gam := sub_pos.mpr hm
  have h2 : 1 / (m - gam) ≤ 1 / (m - E) := one_div_le_one_div_of_le p1 (by linarith)
  rw [offsetCorr_eq hS hm fun i hi => hg.trans_le (hE i hi)]
  set s := 1 / (m - gam) with hs
  have fall : paperAge s (E - m) ≤ paperAge s0 (E - m) := by
    refine paperAge_anti h0 h1 ?_
    have : 1 + s * (E - m) = (E - gam) / (m - gam) := by rw [hs]; field_simp; ring
    rw [this]; exact div_pos (by linarith) p2
  unfold lastCeiling
  refine corr_le_ray (k := paperAge s0 (E - m) - paperAge s (E - m)) hS ?_ (by linarith) fun i hi => ?_
  · refine cov_self_pos ha hb ?_
    simp only [ea, eb.ne', ite_true, ite_false]; norm_num
  · by_cases hi' : x i = E
    · simp only [hi', ite_true]; rw [show ∀ a b : ℝ, a - (b + (b - a) * -1) = 0 from fun a b => by ring, abs_zero]
    · simp only [hi', ite_false, mul_zero, add_zero]
      refine paperAge_move h0 h1 h2 ?_
      have : 1 + 1 / (m - E) * (x i - m) = (x i - E) / (m - E) := by field_simp; ring
      rw [this]; exact div_pos (sub_pos.mpr (lt_of_le_of_ne (hE i hi) (Ne.symm hi'))) p1

end Ceilings

/-- With worse numbers the ceiling is higher: so it holds with any numbers on the safe side of the exact ones. -/
lemma turnedCos_le {top least off top' least' off' : ℝ} (h0 : 0 ≤ off) (h1 : top ≤ top') (h2 : least' ≤ least) (h3 : off ≤ off') :
    turnedCos top least off ≤ turnedCos top' least' off' := by
  unfold turnedCos
  by_cases h : off' < least'
  · have l0 : 0 < least' := (h0.trans h3).trans_lt h
    rw [ite_eq_left h, ite_eq_left ((h3.trans_lt h).trans_le h2)]
    have a : arcsin (off / least) ≤ arcsin (off' / least') := monotone_arcsin (div_le_div₀ (h0.trans h3) h3 l0 h2)
    have b := arccos_le_arccos h1
    refine cos_le_cos_of_nonneg_of_le_pi (le_max_right _ _) (max_le ?_ pi_pos.le) (max_le_max (by linarith) le_rfl)
    linarith [arccos_le_pi top, arcsin_nonneg.mpr (div_nonneg h0 (l0.le.trans h2))]
  · rw [ite_eq_right h]; split_ifs
    · exact cos_le_one _
    · exact le_rfl

/-! ## The pieces together -/

/-- **The offsets from `s0` to `s1`, `s = 1 / (m - offset)`, are settled with the number `c`:** the stretch is one piece with a ceiling of `c` at most, or it is cut in two that are settled
(`cut`). A piece is `inside`, before the end `1 / (m - E)`; or it goes to the end, where `E` is before every plotted age (`toBefore`) or is the first of them (`toFirst`). -/
inductive Settled (S : Finset ι) (x Y : ι → ℝ) (m E c : ℝ) : ℝ → ℝ → Prop
  | inside {s0 s1 : ℝ} : 0 ≤ s0 → s1 < 1 / (m - E) → pieceCeiling S x Y m s0 s1 ≤ c → Settled S x Y m E c s0 s1
  | toBefore {s0 : ℝ} : 0 ≤ s0 → (∀ i ∈ S, E < x i) → pieceCeiling S x Y m s0 (1 / (m - E)) ≤ c → Settled S x Y m E c s0 (1 / (m - E))
  | toFirst {s0 : ℝ} : 0 ≤ s0 → (∃ i ∈ S, x i = E) → lastCeiling S x Y m E s0 ≤ c → Settled S x Y m E c s0 (1 / (m - E))
  | cut {s0 s s1 : ℝ} : Settled S x Y m E c s0 s → Settled S x Y m E c s s1 → Settled S x Y m E c s0 s1

section Together

variable {S : Finset ι} {x Y : ι → ℝ} {m E c s0 s1 gam eps : ℝ}

/-- Every offset of a settled stretch has a correlation of `c` at most. -/
theorem settled_le (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (hEm : E < m) (st : Settled S x Y m E c s0 s1) :
    ∀ gam < E, s0 ≤ 1 / (m - gam) → 1 / (m - gam) ≤ s1 → offsetCorr S x Y gam ≤ c := by
  have hS := h.nonempty
  have pE : 0 < m - E := sub_pos.mpr hEm
  have at_end : ∀ i, 1 + 1 / (m - E) * (x i - m) = (x i - E) / (m - E) := fun i => by field_simp; ring
  induction st with
  | @inside s0 s1 h0 h1 hc =>
    intro gam hg a b
    refine (offset_piece_ceiling hS h0 (fun i hi => ?_) (hg.trans hEm) a b).trans hc
    have s1' : 0 ≤ s1 := h0.trans (a.trans b)
    have k1 : 1 + s1 * (E - m) ≤ 1 + s1 * (x i - m) := by linarith [mul_le_mul_of_nonneg_left (hE i hi) s1']
    have k2 : s1 * (m - E) < 1 := (lt_div_iff₀ pE).mp h1
    linarith
  | toBefore h0 hx hc =>
    intro gam hg a b
    exact (offset_piece_ceiling hS h0 (fun i hi => by rw [at_end]; exact div_pos (sub_pos.mpr (hx i hi)) pE) (hg.trans hEm) a b).trans hc
  | toFirst h0 hf hc =>
    intro gam hg a b
    obtain ⟨-, i, hi, j, hj, hlt, -⟩ := h
    exact (offset_last_ceiling hE hf ⟨j, hj, (hE i hi).trans_lt hlt⟩ hEm h0 hg a).trans hc
  | @cut s0 s s1 _ _ h1 h2 =>
    intro gam hg a b
    rcases le_total (1 / (m - gam)) s with k | k
    · exact h1 gam hg a k
    · exact h2 gam hg k b

lemma s_range (hEm : E < m) (hg : gam < E) : 0 < 1 / (m - gam) ∧ 1 / (m - gam) < 1 / (m - E) :=
  ⟨one_div_pos.mpr (by linarith), one_div_lt_one_div_of_lt (by linarith) (by linarith)⟩

/-- **The cover** (what the code does). The plot rises, no plotted age is before `E`, and `m` is any age after `E`. If the pieces cover all `s` from 0 to `1 / (m - E)`, that is all offsets
below `E`, and each has a ceiling of `c` at most, no offset below `E` has a correlation above `c`. -/
theorem offset_ceiling_of_pieces (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (hEm : E < m) {J : Type*} {lo hi : J → ℝ}
    (cover : ∀ s, 0 < s → s < 1 / (m - E) → ∃ j, lo j ≤ s ∧ s ≤ hi j) (st : ∀ j, Settled S x Y m E c (lo j) (hi j)) :
    ∀ gam < E, offsetCorr S x Y gam ≤ c := by
  intro gam hg
  obtain ⟨a, b⟩ := s_range hEm hg
  obtain ⟨j, k1, k2⟩ := cover _ a b
  exact settled_le h hE hEm (st j) gam hg k1 k2

/-- The same for a first set of pieces from 0 to the end, of which some are halved, and halved again, till no ceiling is above `c`. -/
theorem offset_ceiling_of_cuts (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (hEm : E < m) (st : Settled S x Y m E c 0 (1 / (m - E))) :
    ∀ gam < E, offsetCorr S x Y gam ≤ c := fun gam hg =>
  settled_le h hE hEm st gam hg (s_range hEm hg).1.le (s_range hEm hg).2.le

/-- **The fit in hand is within `eps` of the best** if `c` is no more than its own correlation and `eps`. -/
theorem offset_fit_within (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (hEm : E < m) (st : Settled S x Y m E c 0 (1 / (m - E)))
    (hc : c ≤ offsetCorr S x Y gam + eps) : ∀ gam' < E, offsetCorr S x Y gam' ≤ offsetCorr S x Y gam + eps := fun gam' hg =>
  (offset_ceiling_of_cuts h hE hEm st gam' hg).trans hc

/-- The correlation at the first plotted age, as the offset rises to it, without a word on the positions after it. -/
lemma tendsto_offset_first (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (hf : ∃ i ∈ S, x i = E) :
    Tendsto (offsetCorr S x Y) (𝓝[<] E) (𝓝 (corr S (laterThan E x) Y)) := by
  have hS := h.nonempty
  obtain ⟨a, ha, ea⟩ := hf
  obtain ⟨b, hb, eb⟩ : ∃ j ∈ S, E < x j := by obtain ⟨-, i, hi, j, hj, hlt, -⟩ := h; exact ⟨j, hj, (hE i hi).trans_lt hlt⟩
  have J0 : ∀ i, x i = E → laterThan E x i = 0 := fun i hi => by unfold laterThan; exact ite_eq_left hi
  have J1 : ∀ i, x i ≠ E → laterThan E x i = 1 := fun i hi => by unfold laterThan; exact ite_eq_right hi
  have near : Tendsto (fun gam => E - gam) (𝓝[<] E) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have : Continuous fun gam : ℝ => E - gam := by fun_prop
      have := this.tendsto E
      rw [sub_self] at this
      exact this.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with g hg using sub_pos.mpr (show g < E from hg)
  have L : Tendsto (fun gam => -log (E - gam)) (𝓝[<] E) atTop := tendsto_neg_atBot_atTop.comp (tendsto_log_nhdsGT_zero.comp near)
  have lim : ∀ i ∈ S, Tendsto (fun gam => 1 + (-log (E - gam))⁻¹ * log (x i - gam)) (𝓝[<] E) (𝓝 (laterThan E x i)) := by
    intro i hi
    by_cases hx : x i = E
    · rw [J0 i hx]
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [L.eventually_gt_atTop 0] with g hg
      have ne : log (E - g) ≠ 0 := fun h0 => by rw [h0] at hg; linarith
      rw [hx, inv_neg, neg_mul, inv_mul_cancel₀ ne]; ring
    · have pos : 0 < x i - E := sub_pos.mpr (lt_of_le_of_ne (hE i hi) (Ne.symm hx))
      have k : Tendsto (fun gam => log (x i - gam)) (𝓝[<] E) (𝓝 (log (x i - E))) :=
        ((continuousAt_const.sub continuousAt_id).log pos.ne').tendsto.mono_left nhdsWithin_le_nhds
      have := ((tendsto_inv_atTop_zero.comp L).mul k).const_add 1
      rw [zero_mul, add_zero] at this
      rw [J1 i hx]; exact this
  refine (tendsto_corr lim (cov_self_pos ha hb (by rw [J0 a ea, J1 b eb.ne']; exact zero_ne_one)) h.right_pos).congr' ?_
  filter_upwards [L.eventually_gt_atTop 0] with g hg
  exact corr_shift hS (inv_pos.mpr hg) 1 _ Y

/-- **The proven fit, with the offset up to the first plotted age `E`.** All pieces are settled with `c`; some offset that was met (`met`) has a correlation as high as that with the ages
themselves and as that at the end; and `c` is no more than the correlation of the fit's own offset `gam` and `eps`. Then there is a best offset, and its correlation is no more than `eps`
above the fit's. -/
theorem offset_fit_proven_first (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (hf : ∃ i ∈ S, x i = E) (hEm : E < m) (st : Settled S x Y m E c 0 (1 / (m - E)))
    {met : ℝ} (hmet : met < E) (ends : max (corr S x Y) (corr S (laterThan E x) Y) ≤ offsetCorr S x Y met) (hc : c ≤ offsetCorr S x Y gam + eps) :
    ∃ top, IsBestOffset S x Y E top ∧ offsetCorr S x Y top ≤ offsetCorr S x Y gam + eps := by
  obtain ⟨top, ht, hb⟩ := (highest_between_iff (continuousOn_offsetCorr h hE) (tendsto_offset_far h) (tendsto_offset_first h hE hf)).mpr ⟨met, hmet, ends⟩
  exact ⟨top, ⟨ht, hb⟩, offset_fit_within h hE hEm st hc top ht⟩

/-- **And where a unit is known to have failed by an age `E` before the first plotted one.** -/
theorem offset_fit_proven_before (h : Rises S x Y) (hE : ∀ i ∈ S, E < x i) (hEm : E < m) (st : Settled S x Y m E c 0 (1 / (m - E)))
    {met : ℝ} (hmet : met < E) (ends : max (corr S x Y) (offsetCorr S x Y E) ≤ offsetCorr S x Y met) (hc : c ≤ offsetCorr S x Y gam + eps) :
    ∃ top, IsBestOffset S x Y E top ∧ offsetCorr S x Y top ≤ offsetCorr S x Y gam + eps := by
  obtain ⟨top, hb⟩ := (offset_best_iff_before h hE).mpr ⟨met, hmet, ends⟩
  exact ⟨top, hb, offset_fit_within h (fun i hi => (hE i hi).le) hEm st hc top hb.1⟩

end Together

/-! ## That there is none -/

/-- The slope of the correlation in `s` has the sign of this number, with `u` the plot and `du` its slope. -/
noncomputable def fallSign (S : Finset ι) (Y u du : ι → ℝ) : ℝ :=
  cov S du Y / √(cov S Y Y) * cov S u u - cov S u Y / √(cov S Y Y) * cov S u du

/-- The most that `fallSign` changes when `u` moves by `d1` and `du` by `d2` at most. -/
noncomputable def fallChange (S : Finset ι) (u du : ι → ℝ) (d1 d2 : ℝ) : ℝ :=
  2 * d2 * (√(cov S u u) + d1) ^ 2 + 4 * (√(cov S u u) + d1) * (√(cov S du du) + d2) * d1

/-- **The first piece falls**, from `s = 0`, the ages themselves, to `s1`: the sign at 0 is below 0 by more than it can change over the piece. -/
def FirstFalls (S : Finset ι) (x Y : ι → ℝ) (m s1 : ℝ) : Prop :=
  fallSign S Y (fun i => paperAge 0 (x i - m)) (fun i => paperSlope 0 (x i - m)) +
    fallChange S (fun i => paperAge 0 (x i - m)) (fun i => paperSlope 0 (x i - m)) (plainLength S fun i => paperAge s1 (x i - m) - paperAge 0 (x i - m))
      (plainLength S fun i => paperSlope s1 (x i - m) - paperSlope 0 (x i - m)) < 0

section Falls

open RealInnerProductSpace

variable {S : Finset ι} {x Y : ι → ℝ} {m E c s s0 s1 gam : ℝ}

/-- How far the sign can change, for vectors. -/
lemma sign_moves {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {a a' b b' v : V} {d1 d2 : ℝ} (hv : ‖v‖ ≤ 1) (h1 : ‖b - a‖ ≤ d1) (h2 : ‖b' - a'‖ ≤ d2) :
    ⟪b', v⟫ * ⟪b, b⟫ - ⟪b, v⟫ * ⟪b, b'⟫ ≤ ⟪a', v⟫ * ⟪a, a⟫ - ⟪a, v⟫ * ⟪a, a'⟫ + (2 * d2 * (‖a‖ + d1) ^ 2 + 4 * (‖a‖ + d1) * (‖a'‖ + d2) * d1) := by
  have e1 : b = a + (b - a) := by abel
  have e2 : b' = a' + (b' - a') := by abel
  set z := b - a
  set z' := b' - a'
  rw [e1, e2]
  have d10 : 0 ≤ d1 := (norm_nonneg _).trans h1
  have d20 : 0 ≤ d2 := (norm_nonneg _).trans h2
  have n0 := norm_nonneg a
  have n0' := norm_nonneg a'
  set U := ‖a‖ + d1 with hU
  set W := ‖a'‖ + d2 with hW
  have U0 : 0 ≤ U := by positivity
  have W0 : 0 ≤ W := by positivity
  have aU : ‖a‖ ≤ U := by linarith
  have aW : ‖a'‖ ≤ W := by linarith
  have bU : ‖a + z‖ ≤ U := (norm_add_le _ _).trans (by linarith)
  have bW : ‖a' + z'‖ ≤ W := (norm_add_le _ _).trans (by linarith)
  -- a product of two is at most that of two numbers above their lengths
  have pr : ∀ (p q : V) (P Q : ℝ), ‖p‖ ≤ P → ‖q‖ ≤ Q → |⟪p, q⟫| ≤ P * Q := fun p q P Q hp hq =>
    (abs_real_inner_le_norm p q).trans (mul_le_mul hp hq (norm_nonneg _) ((norm_nonneg _).trans hp))
  have pp : ∀ (a b A B : ℝ), |a| ≤ A → |b| ≤ B → |a * b| ≤ A * B := fun a b A B ha hb => by
    rw [abs_mul]; exact mul_le_mul ha hb (abs_nonneg _) ((abs_nonneg _).trans ha)
  have eq : ⟪a' + z', v⟫ * ⟪a + z, a + z⟫ - ⟪a + z, v⟫ * ⟪a + z, a' + z'⟫ = ⟪a', v⟫ * ⟪a, a⟫ - ⟪a, v⟫ * ⟪a, a'⟫ +
      (⟪z', v⟫ * ⟪a + z, a + z⟫ + ⟪a', v⟫ * ⟪z, a + z⟫ + ⟪a', v⟫ * ⟪z, a⟫ - ⟪z, v⟫ * ⟪a + z, a' + z'⟫ - ⟪a, v⟫ * ⟪z, a' + z'⟫ - ⟪a, v⟫ * ⟪a, z'⟫) := by
    simp only [inner_add_left, inner_add_right, real_inner_comm a z]; ring
  have t1 := (abs_le.mp (pp _ _ _ _ (pr z' v _ _ h2 hv) (pr (a + z) (a + z) _ _ bU bU))).2
  have t2 := (abs_le.mp (pp _ _ _ _ (pr a' v _ _ aW hv) (pr z (a + z) _ _ h1 bU))).2
  have t3 := (abs_le.mp (pp _ _ _ _ (pr a' v _ _ aW hv) (pr z a _ _ h1 aU))).2
  have t4 := (abs_le.mp (pp _ _ _ _ (pr z v _ _ h1 hv) (pr (a + z) (a' + z') _ _ bU bW))).1
  have t5 := (abs_le.mp (pp _ _ _ _ (pr a v _ _ aU hv) (pr z (a' + z') _ _ h1 bW))).1
  have t6 := (abs_le.mp (pp _ _ _ _ (pr a v _ _ aU hv) (pr a z' _ _ aU h2))).1
  rw [eq]
  nlinarith

lemma fallSign_le (hS : S.Nonempty) (hY : 0 < cov S Y Y) {u du u' du' : ι → ℝ} {R R' : ι → ℝ} (h1 : ∀ i ∈ S, |u' i - u i| ≤ |R i|) (h2 : ∀ i ∈ S, |du' i - du i| ≤ |R' i|) :
    fallSign S Y u' du' ≤ fallSign S Y u du + fallChange S u du (plainLength S R) (plainLength S R') := by
  have len : ∀ R : ι → ℝ, plainLength S (fun i => |R i|) = plainLength S R := fun R => by unfold plainLength; simp only [sq_abs]
  have a1 := devVec_near hS h1
  have a2 := devVec_near hS h2
  rw [len] at a1 a2
  have sY := sqrt_pos.mpr hY
  have k := sign_moves (v := (√(cov S Y Y))⁻¹ • devVec S Y) (by
    rw [norm_smul, devVec_norm, norm_inv, Real.norm_of_nonneg sY.le, inv_mul_cancel₀ sY.ne']) a1 a2
  simp only [real_inner_smul_right, devVec_inner, devVec_norm] at k
  unfold fallSign fallChange
  simp only [div_eq_inv_mul]
  exact k

lemma avg_deriv {u : ℝ → ι → ℝ} {du : ι → ℝ} (hu : ∀ i ∈ S, HasDerivAt (fun s => u s i) (du i) s) : HasDerivAt (fun s => avg S (u s)) (avg S du) s :=
  (HasDerivAt.fun_sum hu).div_const _

lemma cov_deriv {u v : ℝ → ι → ℝ} {du dv : ι → ℝ} (hu : ∀ i ∈ S, HasDerivAt (fun s => u s i) (du i) s) (hv : ∀ i ∈ S, HasDerivAt (fun s => v s i) (dv i) s) :
    HasDerivAt (fun s => cov S (u s) (v s)) (cov S du (v s) + cov S (u s) dv) s := by
  unfold cov
  rw [← sum_add_distrib]
  exact HasDerivAt.fun_sum fun i hi => ((hu i hi).sub (avg_deriv hu)).mul ((hv i hi).sub (avg_deriv hv))

/-- The slope of the correlation. -/
lemma corr_deriv {u : ℝ → ι → ℝ} {du : ι → ℝ} (hu : ∀ i ∈ S, HasDerivAt (fun s => u s i) (du i) s) (h0 : 0 < cov S (u s) (u s)) (hY : 0 < cov S Y Y) :
    HasDerivAt (fun s => corr S (u s) Y) (fallSign S Y (u s) du / (√(cov S (u s) (u s)) * cov S (u s) (u s))) s := by
  have d1 : HasDerivAt (fun s => cov S (u s) Y) (cov S du Y) s :=
    (cov_deriv (v := fun _ => Y) (dv := fun _ => 0) hu fun i _ => hasDerivAt_const s _).congr_deriv (by
      have : cov S (u s) (fun _ => 0) = 0 := by unfold cov avg; simp
      rw [this, add_zero])
  have d2 : HasDerivAt (fun s => cov S (u s) (u s)) (2 * cov S (u s) du) s := (cov_deriv hu hu).congr_deriv (by rw [cov_comm du]; ring)
  have s0 := sqrt_pos.mpr h0
  have sY := sqrt_pos.mpr hY
  refine (d1.div ((d2.sqrt h0.ne').mul_const (√(cov S Y Y))) (mul_pos s0 sY).ne').congr_deriv ?_
  have e := sq_sqrt h0.le
  unfold fallSign
  set r := √(cov S (u s) (u s))
  rw [← e]
  field_simp

/-- **On such a first piece the correlation falls all the way** as `s` rises, and is below that with the ages themselves. -/
theorem first_piece_falls (h : Rises S x Y) (hx : ∀ i ∈ S, 0 < 1 + s1 * (x i - m)) (hf : FirstFalls S x Y m s1) :
    StrictAntiOn (offsetCorr S x Y) {gam | gam < m ∧ 1 / (m - gam) ≤ s1} ∧ ∀ gam < m, 1 / (m - gam) ≤ s1 → offsetCorr S x Y gam < corr S x Y := by
  have hS := h.nonempty
  have hY := h.right_pos
  set F : ℝ → ℝ := fun s => corr S (fun i => paperAge s (x i - m)) Y with hF
  -- the slope
  have dF : ∀ s ∈ Set.Ioc 0 s1, ∃ d < 0, HasDerivAt F d s := by
    intro s hs
    have k := fallSign_le (Y := Y) hS hY (u := fun i => paperAge 0 (x i - m)) (du := fun i => paperSlope 0 (x i - m)) (u' := fun i => paperAge s (x i - m))
      (du' := fun i => paperSlope s (x i - m)) (R := fun i => paperAge s1 (x i - m) - paperAge 0 (x i - m)) (R' := fun i => paperSlope s1 (x i - m) - paperSlope 0 (x i - m))
      (fun i hi => paperAge_move le_rfl hs.1.le hs.2 (hx i hi)) (fun i hi => paperSlope_move le_rfl hs.1.le hs.2 (hx i hi))
    have neg := k.trans_lt hf
    have pos : 0 < cov S (fun i => paperAge s (x i - m)) (fun i => paperAge s (x i - m)) := by
      refine lt_of_le_of_ne (cov_self_nonneg _) fun h0 => ?_
      have z : ∀ g, cov S (fun i => paperAge s (x i - m)) g = 0 := fun g => by rw [cov_comm]; exact cov_flat h0.symm g
      unfold fallSign at neg
      rw [z, z, z] at neg; simp at neg
    have s0 := sqrt_pos.mpr pos
    exact ⟨_, div_neg_of_neg_of_pos neg (mul_pos s0 pos),
      corr_deriv (u := fun s i => paperAge s (x i - m)) (fun i hi => paperAge_deriv hs.1 (paper_pos_mem le_rfl hs.1.le hs.2 (hx i hi))) pos hY⟩
  have anti : StrictAntiOn F (Set.Ioc 0 s1) := by
    refine strictAntiOn_of_deriv_neg (convex_Ioc 0 s1) (fun s hs => ?_) fun s hs => ?_
    · obtain ⟨d, -, hd⟩ := dF s hs; exact hd.continuousAt.continuousWithinAt
    · obtain ⟨d, h0, hd⟩ := dF s (interior_subset hs); rw [hd.deriv]; exact h0
  have mem : ∀ gam, gam < m → 1 / (m - gam) ≤ s1 → 1 / (m - gam) ∈ Set.Ioc 0 s1 ∧ offsetCorr S x Y gam = F (1 / (m - gam)) := by
    intro gam hg hs
    have p : 0 < m - gam := sub_pos.mpr hg
    have p' : 0 < 1 / (m - gam) := one_div_pos.mpr p
    refine ⟨⟨p', hs⟩, offsetCorr_eq hS hg fun i hi => ?_⟩
    have k := paper_pos_mem le_rfl p'.le hs (hx i hi)
    rw [show 1 + 1 / (m - gam) * (x i - m) = (x i - gam) / (m - gam) by field_simp; ring] at k
    linarith [(div_pos_iff_of_pos_right p).mp k]
  have down : StrictAntiOn (offsetCorr S x Y) {gam | gam < m ∧ 1 / (m - gam) ≤ s1} := by
    rintro a ⟨a1, a2⟩ b ⟨b1, b2⟩ hab
    obtain ⟨ma, ea⟩ := mem a a1 a2
    obtain ⟨mb, eb⟩ := mem b b1 b2
    rw [ea, eb]
    exact anti ma mb (one_div_lt_one_div_of_lt (by linarith) (by linarith))
  refine ⟨down, fun gam hg hs => ?_⟩
  have lower : ∀ g ≤ gam, g < m ∧ 1 / (m - g) ≤ s1 := fun g hle => ⟨by linarith, (one_div_le_one_div_of_le (by linarith) (by linarith)).trans hs⟩
  have step : offsetCorr S x Y gam < offsetCorr S x Y (gam - 1) := down (lower _ (by linarith)) (lower _ le_rfl) (by linarith)
  refine step.trans_le (ge_of_tendsto (tendsto_offset_far h) ?_)
  filter_upwards [eventually_le_atBot (gam - 1)] with g hg'
  exact down.antitoneOn (lower _ (by linarith)) (lower _ (by linarith)) hg'

/-- **There is no best offset.** The plot rises, no plotted age is before `E`, and `m` is after `E`. On a first piece from `s = 0` to `s1` the correlation falls all the way (`FirstFalls`),
and all the others, from `s1` to the end, are settled with a number `c` below the correlation with the ages themselves. Then every offset has a correlation below that, and none is the best. -/
theorem offset_none (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (hEm : E < m) (h1 : 0 ≤ s1) (h2 : s1 < 1 / (m - E)) (hf : FirstFalls S x Y m s1)
    (st : Settled S x Y m E c s1 (1 / (m - E))) (hc : c < corr S x Y) :
    (∀ gam < E, offsetCorr S x Y gam < corr S x Y) ∧ ¬∃ gam, IsBestOffset S x Y E gam := by
  have pE : 0 < m - E := sub_pos.mpr hEm
  have all : ∀ gam < E, offsetCorr S x Y gam < corr S x Y := by
    intro gam hg
    rcases le_total (1 / (m - gam)) s1 with k | k
    · refine (first_piece_falls h (fun i hi => ?_) hf).2 gam (hg.trans hEm) k
      have k1 : 1 + s1 * (E - m) ≤ 1 + s1 * (x i - m) := by linarith [mul_le_mul_of_nonneg_left (hE i hi) h1]
      have k2 : s1 * (m - E) < 1 := (lt_div_iff₀ pE).mp h2
      linarith
    · exact (settled_le h hE hEm st gam hg k (s_range hEm hg).2.le).trans_lt hc
  refine ⟨all, ?_⟩
  rintro ⟨gam, hg, hb⟩
  refine absurd (all gam hg) (not_lt.mpr (le_of_tendsto (tendsto_offset_far h) ?_))
  filter_upwards [eventually_lt_atBot E] with g hg' using hb g hg'

end Falls

end Surpyval

#print axioms Surpyval.paperAge_chord
#print axioms Surpyval.cos_turned
#print axioms Surpyval.lineCos_le_seg
#print axioms Surpyval.lineCos_le_ray
#print axioms Surpyval.turnedCos_le
#print axioms Surpyval.offset_piece_ceiling
#print axioms Surpyval.ages_piece_ceiling
#print axioms Surpyval.offset_last_ceiling
#print axioms Surpyval.offset_ceiling_of_pieces
#print axioms Surpyval.offset_ceiling_of_cuts
#print axioms Surpyval.offset_fit_within
#print axioms Surpyval.offset_fit_proven_first
#print axioms Surpyval.offset_fit_proven_before
#print axioms Surpyval.first_piece_falls
#print axioms Surpyval.offset_none
