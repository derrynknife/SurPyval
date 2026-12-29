import SurpyvalProofs.OtherMeasuresOffsetCurve

/-!
# The scale of an offset between its tangent and its chord

`docs/proofs/other_measures.rst`, for Theorem 13. `y_s(d)` is the integral of `1 / (1 + s v)` from 0 to `d`, and that is convex in `s` for each `v`. So on a piece from `s = l` to `s = h` it is, for `d ≥ 0`, above its tangent at `l` and below its chord, and for `d ≤ 0` the other way round; and the way between two ages, and the slope
`1 / (1 + s d)`, are below their chords.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresOffsetChord

open Surpyval.OtherMeasuresOffsetCurve

/-- The slope of `y_s(d)` in `s`, at `s = l`. -/
noncomputable def turn (l d : ℝ) : ℝ := -∫ v in (0:ℝ)..d, v / (1 + l * v) ^ 2

/-- How far along the piece `s` is, from 0 to 1. -/
noncomputable def along (l h s : ℝ) : ℝ := (s - l) / (h - l)

lemma along_mem {l h s : ℝ} (hlh : l < h) (hs : s ∈ Icc l h) : along l h s ∈ Icc (0:ℝ) 1 :=
  ⟨div_nonneg (sub_nonneg.2 hs.1) (sub_pos.2 hlh).le, (div_le_one (sub_pos.2 hlh)).2 (by linarith [hs.2])⟩

lemma along_mix {l h : ℝ} (hlh : l < h) (s : ℝ) : s = (1 - along l h s) * l + along l h s * h := by
  have := (sub_pos.2 hlh).ne'; unfold along; field_simp; ring

/-- Between two places with `1 + s v > 0` at both ends it is so all the way. -/
lemma room_between {s x y v : ℝ} (hx : 0 < 1 + s * x) (hy : 0 < 1 + s * y) (hv : v ∈ uIcc x y) : 0 < 1 + s * v := by
  rcases le_total 0 s with h | h
  · rcases le_total x y with c | c
    · rw [uIcc_of_le c] at hv; have := mul_le_mul_of_nonneg_left hv.1 h; linarith
    · rw [uIcc_of_ge c] at hv; have := mul_le_mul_of_nonneg_left hv.1 h; linarith
  · rcases le_total x y with c | c
    · rw [uIcc_of_le c] at hv; have := mul_le_mul_of_nonpos_left hv.2 h; linarith
    · rw [uIcc_of_ge c] at hv; have := mul_le_mul_of_nonpos_left hv.2 h; linarith

lemma part_int {s x y : ℝ} (hx : 0 < 1 + s * x) (hy : 0 < 1 + s * y) : IntervalIntegrable (fun v => 1 / (1 + s * v)) MeasureTheory.volume x y :=
  ContinuousOn.intervalIntegrable fun v hv => by
    have c : ContinuousAt (fun v => 1 + s * v) v := by fun_prop
    exact (continuousAt_const.div c (room_between hx hy hv).ne').continuousWithinAt

lemma turn_int {l x y : ℝ} (hx : 0 < 1 + l * x) (hy : 0 < 1 + l * y) : IntervalIntegrable (fun v => v / (1 + l * v) ^ 2) MeasureTheory.volume x y :=
  ContinuousOn.intervalIntegrable fun v hv => by
    have c : ContinuousAt (fun v => (1 + l * v) ^ 2) v := by fun_prop
    exact (continuousAt_id.div c (pow_pos (room_between hx hy hv) 2).ne').continuousWithinAt

/-- The way between two places as an integral. -/
lemma way_integral {s x y : ℝ} (hx : 0 < 1 + s * x) (hy : 0 < 1 + s * y) : ∫ v in x..y, 1 / (1 + s * v) = bentAge s y - bentAge s x :=
  intervalIntegral.integral_eq_sub_of_hasDerivAt (fun _ hv => bentAge_slope (room_between hx hy hv)) (part_int hx hy)

/-! ## For each `v` -/

lemma below_chord {l h s v : ℝ} (hlh : l < h) (hs : s ∈ Icc l h) (hl : 0 < 1 + l * v) (hh : 0 < 1 + h * v) :
    1 / (1 + s * v) ≤ 1 / (1 + l * v) + along l h s * (1 / (1 + h * v) - 1 / (1 + l * v)) := by
  obtain ⟨k0, k1⟩ := along_mem hlh hs
  have e := along_mix hlh s
  set k := along l h s
  have e' : 1 + s * v = (1 - k) * (1 + l * v) + k * (1 + h * v) := by rw [e]; ring
  have p : 0 < 1 + s * v := by
    rw [e']
    rcases k0.eq_or_lt with c | c
    · rw [← c]; linarith
    · exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.2 k1) hl.le) (mul_pos c hh)
  rw [div_le_iff₀ p, e']
  set A := 1 + l * v
  set B := 1 + h * v
  have : (1 / A + k * (1 / B - 1 / A)) * ((1 - k) * A + k * B) - 1 = k * (1 - k) * (A - B) ^ 2 / (A * B) := by field_simp; ring
  have : 0 ≤ k * (1 - k) * (A - B) ^ 2 / (A * B) := by have := sub_nonneg.2 k1; positivity
  linarith

lemma above_tangent {l s v : ℝ} (hl : 0 < 1 + l * v) (hs : 0 < 1 + s * v) : 1 / (1 + l * v) - (s - l) * (v / (1 + l * v) ^ 2) ≤ 1 / (1 + s * v) := by
  have e : 1 / (1 + s * v) - (1 / (1 + l * v) - (s - l) * (v / (1 + l * v) ^ 2)) = (s - l) ^ 2 * v ^ 2 / ((1 + s * v) * (1 + l * v) ^ 2) := by
    have h1 := hl.ne'
    have h2 := hs.ne'
    rw [eq_div_iff (mul_ne_zero h2 (pow_ne_zero 2 h1))]
    have e1 : 1 / (1 + s * v) * (1 + s * v) = 1 := one_div_mul_cancel h2
    have e2 : 1 / (1 + l * v) * (1 + l * v) = 1 := one_div_mul_cancel h1
    have e3 : v / (1 + l * v) ^ 2 * (1 + l * v) ^ 2 = v := div_mul_cancel₀ _ (pow_ne_zero 2 h1)
    linear_combination (1 + l * v) ^ 2 * e1 - (1 + l * v) * (1 + s * v) * e2 + (s - l) * (1 + s * v) * e3
  have : 0 ≤ (s - l) ^ 2 * v ^ 2 / ((1 + s * v) * (1 + l * v) ^ 2) := by positivity
  linarith

/-! ## The ways -/

/-- The way between two ages is below its chord. -/
lemma way_below_chord {l h s x y : ℝ} (hlh : l < h) (hs : s ∈ Icc l h) (hxy : x ≤ y) (lx : 0 < 1 + l * x) (ly : 0 < 1 + l * y) (hx : 0 < 1 + h * x) (hy : 0 < 1 + h * y) :
    bentAge s y - bentAge s x ≤ (bentAge l y - bentAge l x) + along l h s * ((bentAge h y - bentAge h x) - (bentAge l y - bentAge l x)) := by
  have k := along_mem hlh hs
  have mix : ∀ v, 0 < 1 + l * v → 0 < 1 + h * v → 0 < 1 + s * v := fun v h1 h2 => by
    have e : 1 + s * v = (1 - along l h s) * (1 + l * v) + along l h s * (1 + h * v) := by
      have := along_mix hlh s
      calc 1 + s * v = 1 + ((1 - along l h s) * l + along l h s * h) * v := by rw [← this]
        _ = _ := by ring
    rw [e]
    rcases k.1.eq_or_lt with c | c
    · rw [← c]; linarith
    · exact add_pos_of_nonneg_of_pos (mul_nonneg (sub_nonneg.2 k.2) h1.le) (mul_pos c h2)
  rw [← way_integral (mix x lx hx) (mix y ly hy), ← way_integral lx ly, ← way_integral hx hy, ← intervalIntegral.integral_sub (part_int hx hy) (part_int lx ly), ← intervalIntegral.integral_const_mul,
    ← intervalIntegral.integral_add (part_int lx ly) (((part_int hx hy).sub (part_int lx ly)).const_mul _)]
  refine intervalIntegral.integral_mono_on hxy (part_int (mix x lx hx) (mix y ly hy)) ((part_int lx ly).add (((part_int hx hy).sub (part_int lx ly)).const_mul _)) fun v hv => ?_
  have hv' : v ∈ uIcc x y := by rwa [uIcc_of_le hxy]
  exact below_chord hlh hs (room_between lx ly hv') (room_between hx hy hv')

/-- For `d ≥ 0`, `y_s(d)` is above its tangent, and for `d ≤ 0` below it. -/
lemma tangent_side {l s d : ℝ} (hl : 0 < 1 + l * d) (hs : 0 < 1 + s * d) :
    (0 ≤ d → bentAge l d + (s - l) * turn l d ≤ bentAge s d) ∧ (d ≤ 0 → bentAge s d ≤ bentAge l d + (s - l) * turn l d) := by
  have z : ∀ r : ℝ, 0 < 1 + r * 0 := fun r => by simp
  have int : ∀ x y, 0 < 1 + l * x → 0 < 1 + l * y → IntervalIntegrable (fun v => 1 / (1 + l * v) - (s - l) * (v / (1 + l * v) ^ 2)) MeasureTheory.volume x y := fun x y a b => (part_int a b).sub ((turn_int a b).const_mul _)
  have e : bentAge l d + (s - l) * turn l d = ∫ v in (0:ℝ)..d, (1 / (1 + l * v) - (s - l) * (v / (1 + l * v) ^ 2)) := by
    rw [intervalIntegral.integral_sub (part_int (z l) hl) ((turn_int (z l) hl).const_mul _), way_integral (z l) hl, intervalIntegral.integral_const_mul, bentAge_at_zero, turn]; ring
  have e' : bentAge s d = ∫ v in (0:ℝ)..d, 1 / (1 + s * v) := by rw [way_integral (z s) hs, bentAge_at_zero, sub_zero]
  rw [e, e']
  constructor
  · intro d0
    refine intervalIntegral.integral_mono_on d0 (int _ _ (z l) hl) (part_int (z s) hs) fun v hv => ?_
    have hv' : v ∈ uIcc 0 d := by rwa [uIcc_of_le d0]
    exact above_tangent (room_between (z l) hl hv') (room_between (z s) hs hv')
  · intro d0
    rw [intervalIntegral.integral_symm d 0, intervalIntegral.integral_symm d 0]
    refine neg_le_neg (intervalIntegral.integral_mono_on d0 (int _ _ hl (z l)) (part_int hs (z s)) fun v hv => ?_)
    have hv' : v ∈ uIcc d 0 := by rwa [uIcc_of_le d0]
    exact above_tangent (room_between hl (z l) hv') (room_between hs (z s) hv')

/-- For `d ≥ 0` it is below its chord, and for `d ≤ 0` above it. -/
lemma chord_side {l h s d : ℝ} (hlh : l < h) (hs : s ∈ Icc l h) (hl : 0 < 1 + l * d) (hh : 0 < 1 + h * d) :
    (0 ≤ d → bentAge s d ≤ bentAge l d + along l h s * (bentAge h d - bentAge l d)) ∧ (d ≤ 0 → bentAge l d + along l h s * (bentAge h d - bentAge l d) ≤ bentAge s d) := by
  have z : ∀ r : ℝ, 0 < 1 + r * 0 := fun r => by simp
  constructor
  · intro d0
    have := way_below_chord hlh hs d0 (z l) hl (z h) hh
    simp only [bentAge_at_zero, sub_zero] at this; exact this
  · intro d0
    have := way_below_chord hlh hs d0 hl (z l) hh (z h)
    simp only [bentAge_at_zero, zero_sub] at this; linarith

/-- `turn` is the slope of `y_s(d)` in `s`. -/
lemma turn_is_slope {l d : ℝ} (hl : 0 < 1 + l * d) : HasDerivAt (fun s => bentAge s d) (turn l d) l := by
  have z : ∀ r : ℝ, 0 < 1 + r * 0 := fun r => by simp
  have near : ∀ᶠ s in 𝓝 l, 0 < 1 + s * d := (by fun_prop : ContinuousAt (fun s : ℝ => 1 + s * d) l).eventually_const_lt hl
  -- held between the tangent at `l` and the tangent at `s`, which is continuous in `s`
  have cont : ContinuousAt (fun s => turn s d) l := by
    unfold turn
    refine ContinuousAt.neg (intervalIntegral.continuousAt_of_dominated_interval (bound := fun _ => |d| / (min 1 ((1 + l * d) / 2)) ^ 2) ?_ ?_ intervalIntegrable_const ?_)
    · exact .of_forall fun s => (Measurable.aestronglyMeasurable (by fun_prop))
    · have half : ∀ᶠ s in 𝓝 l, (1 + l * d) / 2 < 1 + s * d := (by fun_prop : ContinuousAt (fun s : ℝ => 1 + s * d) l).eventually_const_lt (half_lt_self hl)
      filter_upwards [half] with s hs
      refine .of_forall fun v hv => ?_
      have hv := uIoc_subset_uIcc hv
      have mn : 0 < min 1 ((1 + l * d) / 2) := lt_min one_pos (half_pos hl)
      have k : min 1 ((1 + l * d) / 2) ≤ 1 + s * v := by
        have mem : ∀ r : ℝ, r * v ∈ uIcc 0 (r * d) := fun r => by
          rcases le_total 0 d with c | c
          · rw [uIcc_of_le c] at hv
            rcases le_total 0 r with e | e
            · rw [uIcc_of_le (mul_nonneg e c)]; exact ⟨mul_nonneg e hv.1, mul_le_mul_of_nonneg_left hv.2 e⟩
            · rw [uIcc_of_ge (mul_nonpos_of_nonpos_of_nonneg e c)]; exact ⟨mul_le_mul_of_nonpos_left hv.2 e, mul_nonpos_of_nonpos_of_nonneg e hv.1⟩
          · rw [uIcc_of_ge c] at hv
            rcases le_total 0 r with e | e
            · rw [uIcc_of_ge (mul_nonpos_of_nonneg_of_nonpos e c)]; exact ⟨mul_le_mul_of_nonneg_left hv.1 e, mul_nonpos_of_nonneg_of_nonpos e hv.2⟩
            · rw [uIcc_of_le (mul_nonneg_of_nonpos_of_nonpos e c)]; exact ⟨mul_nonneg_of_nonpos_of_nonpos e hv.2, mul_le_mul_of_nonpos_left hv.1 e⟩
        have := (mem s).1
        rcases le_total 0 (s * d) with c | c
        · rw [min_eq_left c] at this; exact (min_le_left _ _).trans (by linarith)
        · rw [min_eq_right c] at this; exact (min_le_right _ _).trans (by linarith)
      rw [norm_div, norm_of_nonneg (sq_nonneg (1 + s * v)), Real.norm_eq_abs]
      have av : |v| ≤ |d| := by simpa using abs_sub_left_of_mem_uIcc hv
      exact div_le_div₀ (abs_nonneg _) av (pow_pos mn 2) (pow_le_pow_left₀ mn.le k 2)
    · refine .of_forall fun v hv => ?_
      have c : ContinuousAt (fun s => (1 + s * v) ^ 2) l := by fun_prop
      exact continuousAt_const.div c (pow_pos (room_between (z l) hl (uIoc_subset_uIcc hv)) 2).ne'
  rw [hasDerivAt_iff_tendsto_slope]
  have lims : Tendsto (fun s => turn s d) (𝓝[≠] l) (𝓝 (turn l d)) := cont.tendsto.mono_left nhdsWithin_le_nhds
  have dist : Tendsto (fun s => |turn s d - turn l d|) (𝓝[≠] l) (𝓝 0) := by simpa using (lims.sub_const (turn l d)).abs
  refine tendsto_iff_norm_sub_tendsto_zero.2 (squeeze_zero' (.of_forall fun _ => norm_nonneg _) ?_ dist)
  filter_upwards [nhdsWithin_le_nhds near, self_mem_nhdsWithin] with s hs hne
  have hne' : s - l ≠ 0 := sub_ne_zero.2 hne
  -- the tangents at both ends
  have A := tangent_side hl hs
  have B := tangent_side hs hl
  rw [slope_def_field, Real.norm_eq_abs]
  have e : (bentAge s d - bentAge l d) / (s - l) - turn l d = (bentAge s d - bentAge l d - (s - l) * turn l d) / (s - l) := by field_simp
  rw [e, abs_div, div_le_iff₀ (abs_pos.2 hne'), ← abs_mul, mul_comm (turn s d - turn l d)]
  rcases le_total 0 d with c | c
  · have a := A.1 c; have b := B.1 c
    rw [abs_of_nonneg (by linarith)]; exact le_trans (by linarith) (le_abs_self _)
  · have a := A.2 c; have b := B.2 c
    rw [abs_of_nonpos (by linarith)]; exact le_trans (by linarith) (neg_abs_le ((s - l) * (turn s d - turn l d)) |> fun h => by linarith [neg_le_abs ((s - l) * (turn s d - turn l d))] : -((s - l) * (turn s d - turn l d)) ≤ |(s - l) * (turn s d - turn l d)|)

end Surpyval.OtherMeasuresOffsetChord
