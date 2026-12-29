import Mathlib

/-!
# A stretch of the exponential kind has the widest second moment

For Lemma 1 of `docs/proofs/counting_peaks.rst`. `Density J φ`: the density `exp (φ y)`, but for a constant, on an open interval `J`, with `φ` concave there.

* `Density.moments`: all moments of such a law are finite.
* `second_moment`: with `z = x - y` the distance to a point `x` above the interval, `E z ^ 2 ≤ 2 (E z) ^ 2`, and it is an equality only for an exponential law that runs from `x` down without an end.

The page gets it from the mean of what is left. Here it is by the law `exp (-z / m) / m` with the same mean: the two densities cross at two places at most, so the difference times `(z - z₁) (z - z₂)` has one sign.
-/

open Real Set Filter Topology MeasureTheory
open scoped Pointwise

namespace Surpyval.CountingPeaksSpread

/-- A log-concave density on an open interval, but for a constant. -/
structure Density (J : Set ℝ) (φ : ℝ → ℝ) : Prop where
  op : IsOpen J
  ne : J.Nonempty
  conc : ConcaveOn ℝ J φ
  int : IntegrableOn (fun y => exp (φ y)) J

variable {J : Set ℝ} {φ : ℝ → ℝ}

lemma Density.oc (h : Density J φ) : J.OrdConnected := h.conc.1.ordConnected
lemma Density.cont (h : Density J φ) : ContinuousOn φ J := h.conc.continuousOn h.op

/-- A smaller open interval has such a density as well. -/
lemma Density.mono (h : Density J φ) {S : Set ℝ} (hS : IsOpen S) (hc : S.OrdConnected) (hn : S.Nonempty) (hSJ : S ⊆ J) : Density S φ :=
  ⟨hS, hn, h.conc.subset hSJ hc.convex, h.int.mono_set hSJ⟩

lemma Density.mirror (h : Density J φ) : Density (-J) fun y => φ (-y) where
  op := h.op.neg
  ne := h.ne.neg
  conc := by
    refine ⟨h.conc.1.neg, fun x hx y hy a b ha hb hab => ?_⟩
    have := h.conc.2 hx hy ha hb hab
    simpa [mul_neg, neg_add, add_comm] using this
  int := by
    have := (integrable_indicator_iff h.op.measurableSet).2 h.int
    refine (integrable_indicator_iff h.op.neg.measurableSet).1 (this.comp_neg.congr (Eventually.of_forall fun y => ?_))
    by_cases hy : -y ∈ J
    · simp [indicator, hy]
    · simp [indicator, hy]

/-- On the side above 0 the log of the density is below a line that falls. -/
lemma Density.falls (h : Density J φ) : ∃ C k, 0 < k ∧ ∀ y ∈ J, 0 ≤ y → φ y ≤ C - k * y := by
  obtain ⟨a, ha⟩ := h.ne
  -- two points between which the density falls, if there is no end above
  have two : ∃ b ∈ J, ∃ k, 0 < k ∧ ∃ C, ∀ y ∈ J, b ≤ y → φ y ≤ C - k * y := by
    by_cases hB : BddAbove J
    · obtain ⟨B, hB⟩ := hB
      obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp h.op a ha
      have hb : a + r / 2 ∈ J := hball (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
      refine ⟨a + r / 2, hb, 1, one_pos, φ (a + r / 2) + |(φ (a + r / 2) - φ a) / (r / 2)| * (B - (a + r / 2)) + B, fun y hy hby => ?_⟩
      have yB := hB hy
      rcases hby.eq_or_lt with e | lt
      · rw [← e]; have := mul_nonneg (abs_nonneg ((φ (a + r / 2) - φ a) / (r / 2))) (sub_nonneg.mpr (hB hb)); linarith [hB hb]
      · have s := h.conc.slope_anti_adjacent ha hy (show a < a + r / 2 by linarith) lt
        rw [add_sub_cancel_left, div_le_iff₀ (by linarith)] at s
        have := mul_le_mul_of_nonneg_right (le_abs_self ((φ (a + r / 2) - φ a) / (r / 2))) (show 0 ≤ y - (a + r / 2) by linarith)
        have := mul_le_mul_of_nonneg_left (show y - (a + r / 2) ≤ B - (a + r / 2) by linarith) (abs_nonneg ((φ (a + r / 2) - φ a) / (r / 2)))
        linarith
    · have up : ∀ y, a ≤ y → y ∈ J := fun y hy => by
        obtain ⟨z, hz, hyz⟩ := not_bddAbove_iff.mp hB y
        exact h.oc.out ha hz ⟨hy, hyz.le⟩
      obtain ⟨b, hb, hlt⟩ : ∃ b, a < b ∧ φ b < φ a := by
        by_contra hno
        push Not at hno
        have big : IntegrableOn (fun _ => exp (φ a)) (Ioi a) :=
          Integrable.mono' (h.int.mono_set fun y hy => up y (le_of_lt hy)) aestronglyMeasurable_const
            ((ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun y hy => by simpa using hno y hy))
        rw [integrableOn_const_iff] at big
        simp at big
      refine ⟨b, up b hb.le, (φ a - φ b) / (b - a), div_pos (by linarith) (by linarith), φ b + (φ a - φ b) / (b - a) * b, fun y hy hby => ?_⟩
      rcases hby.eq_or_lt with e | lt
      · rw [← e]; linarith
      · have s := h.conc.slope_anti_adjacent ha hy hb lt
        rw [div_le_iff₀ (by linarith)] at s
        have : (φ b - φ a) / (b - a) = -((φ a - φ b) / (b - a)) := by ring
        rw [this] at s; linarith
  obtain ⟨b, hb, k, hk, C, far⟩ := two
  obtain ⟨M, hM⟩ : ∃ M, ∀ y ∈ J, 0 ≤ y → y ≤ b → φ y ≤ M := by
    by_cases h0 : ∃ y₀ ∈ J, y₀ ≤ 0 ∧ y₀ ≤ b
    · obtain ⟨y₀, hy₀, l₀, l₁⟩ := h0
      obtain ⟨M, hM⟩ := (isCompact_Icc.image_of_continuousOn (h.cont.mono (h.oc.out hy₀ hb))).bddAbove
      exact ⟨M, fun y _ hy hyb => hM (mem_image_of_mem _ ⟨l₀.trans hy, hyb⟩)⟩
    · -- all of `J` below `b` is above 0: a line above the density
      obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp h.op b hb
      have hc : b + r / 2 ∈ J := hball (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
      refine ⟨φ b + |(φ (b + r / 2) - φ b) / (r / 2)| * b, fun y hy hy0 hyb => ?_⟩
      rcases hyb.eq_or_lt with e | lt
      · rw [e] at hy0 ⊢; have := mul_nonneg (abs_nonneg ((φ (b + r / 2) - φ b) / (r / 2))) hy0; linarith
      · have s := h.conc.slope_anti_adjacent hy hc lt (show b < b + r / 2 by linarith)
        rw [add_sub_cancel_left, le_div_iff₀ (by linarith)] at s
        have := mul_le_mul_of_nonneg_right (neg_abs_le ((φ (b + r / 2) - φ b) / (r / 2))) (show 0 ≤ b - y by linarith)
        have := mul_le_mul_of_nonneg_left (show b - y ≤ b by linarith) (abs_nonneg ((φ (b + r / 2) - φ b) / (r / 2)))
        linarith
  refine ⟨max C (M + k * |b|), k, hk, fun y hy h0 => ?_⟩
  rcases le_total b y with c | c
  · exact (far y hy c).trans (by linarith [le_max_left C (M + k * |b|)])
  · have := mul_le_mul_of_nonneg_left (c.trans (le_abs_self b)) hk.le
    linarith [hM y hy h0 c, le_max_right C (M + k * |b|)]

/-- **All moments are finite.** -/
lemma Density.moments (h : Density J φ) (n : ℕ) : IntegrableOn (fun y => y ^ n * exp (φ y)) J := by
  obtain ⟨C₁, k₁, hk₁, f₁⟩ := h.falls
  obtain ⟨C₂, k₂, hk₂, f₂⟩ := h.mirror.falls
  set k := min k₁ k₂ with hk
  have k0 : 0 < k := lt_min hk₁ hk₂
  have low : ∀ y ∈ J, φ y ≤ max C₁ C₂ - k * |y| := fun y hy => by
    rcases le_total 0 y with c | c
    · have := mul_le_mul_of_nonneg_right (min_le_left k₁ k₂) c
      rw [abs_of_nonneg c]; linarith [f₁ y hy c, le_max_left C₁ C₂]
    · have := mul_le_mul_of_nonneg_right (min_le_right k₁ k₂) (neg_nonneg.mpr c)
      have g := f₂ (-y) (by simpa using hy) (by linarith)
      rw [neg_neg] at g
      rw [abs_of_nonpos c]; linarith [le_max_right C₁ C₂]
  obtain ⟨A, hA⟩ : ∃ A, ∀ y : ℝ, |y| ^ n ≤ A * exp (k / 2 * |y|) := by
    refine ⟨n.factorial / (k / 2) ^ n, fun y => ?_⟩
    have := pow_div_factorial_le_exp (k / 2 * |y|) (by positivity) n
    rw [mul_pow, div_le_iff₀ (by positivity)] at this
    rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
    linarith
  have dom : Integrable fun y : ℝ => A * exp (max C₁ C₂) * exp (-(k / 2) * |y|) := by
    refine Integrable.const_mul ?_ _
    have hi := integrableOn_exp_mul_Ioi (show -(k / 2) < 0 by linarith) 0
    have lo := integrableOn_exp_mul_Iic (show 0 < k / 2 by linarith) 0
    rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0:ℝ))]
    refine IntegrableOn.union (lo.congr_fun (fun y hy => ?_) measurableSet_Iic) (hi.congr_fun (fun y hy => ?_) measurableSet_Ioi)
    · simp only; rw [abs_of_nonpos hy]; congr 1; ring
    · simp only; rw [abs_of_pos hy]
  refine Integrable.mono' dom.integrableOn (((continuous_pow n).continuousOn.mul (continuous_exp.comp_continuousOn h.cont)).aestronglyMeasurable h.op.measurableSet)
    ((ae_restrict_iff' h.op.measurableSet).2 (Eventually.of_forall fun y hy => ?_))
  rw [Real.norm_eq_abs, abs_mul, abs_pow, abs_exp]
  calc |y| ^ n * exp (φ y) ≤ (A * exp (k / 2 * |y|)) * exp (max C₁ C₂ - k * |y|) := mul_le_mul (hA y) (exp_le_exp.mpr (low y hy)) (exp_pos _).le ((pow_nonneg (abs_nonneg y) n).trans (hA y))
    _ = _ := by rw [mul_assoc, mul_assoc, ← exp_add, ← exp_add]; congr 2; ring

/-- The integrals of an exponential law that runs from `x` down. -/
lemma expo_moments (x : ℝ) {m : ℝ} (hm : 0 < m) (k : ℕ) :
    IntegrableOn (fun y => (x - y) ^ k * exp (-(x - y) / m)) (Iio x) ∧ ∫ y in Iio x, (x - y) ^ k * exp (-(x - y) / m) = k.factorial * m ^ (k + 1) := by
  have hi : IntegrableOn (fun z : ℝ => z ^ k * exp (-z / m)) (Ioi 0) := by
    have := integrableOn_rpow_mul_exp_neg_mul_rpow (s := k) (p := 1) (b := 1 / m) (by have := Nat.cast_nonneg (α := ℝ) k; linarith) one_pos (by positivity)
    refine this.congr_fun (fun z hz => ?_) measurableSet_Ioi
    simp only [rpow_natCast, rpow_one]; congr 2; ring
  have ev : ∫ z in Ioi (0:ℝ), z ^ k * exp (-z / m) = k.factorial * m ^ (k + 1) := by
    have := integral_rpow_mul_exp_neg_mul_Ioi (a := k + 1) (r := 1 / m) (by positivity) (by positivity)
    rw [add_sub_cancel_right, Gamma_nat_eq_factorial] at this
    rw [show (k.factorial : ℝ) * m ^ (k + 1) = (1 / (1 / m)) ^ ((k:ℝ) + 1) * k.factorial by
      rw [one_div_one_div, ← Nat.cast_add_one, rpow_natCast]; ring, ← this]
    refine setIntegral_congr_fun measurableSet_Ioi fun z hz => ?_
    simp only [rpow_natCast]; congr 2; ring
  have ind : (fun y => (Iio x).indicator (fun y => (x - y) ^ k * exp (-(x - y) / m)) y) = fun y => (Ioi 0).indicator (fun z => z ^ k * exp (-z / m)) (x - y) := by
    funext y
    by_cases hy : y < x
    · rw [indicator_of_mem (show y ∈ Iio x from hy), indicator_of_mem (show x - y ∈ Ioi 0 from sub_pos.mpr hy)]
    · rw [indicator_of_notMem (show y ∉ Iio x from hy), indicator_of_notMem (show x - y ∉ Ioi 0 from fun h => hy (sub_pos.mp h))]
  constructor
  · refine (integrable_indicator_iff measurableSet_Iio).1 ?_
    rw [show (Iio x).indicator (fun y => (x - y) ^ k * exp (-(x - y) / m)) = _ from ind]
    exact ((integrable_indicator_iff measurableSet_Ioi).2 hi).comp_sub_left x
  · rw [← integral_indicator measurableSet_Iio, ind, integral_sub_left_eq_self (fun z => (Ioi 0).indicator (fun z => z ^ k * exp (-z / m)) z), integral_indicator measurableSet_Ioi, ev]

/-- The integral of the density over a stretch. -/
noncomputable def mass (φ : ℝ → ℝ) (S : Set ℝ) : ℝ := ∫ y in S, exp (φ y)

lemma mass_pos (h : Density J φ) : 0 < mass φ J := by
  have : (volume.restrict J) ≠ 0 := by
    rw [Ne, Measure.restrict_eq_zero]; exact (h.op.measure_pos volume h.ne).ne'
  have : NeZero (volume.restrict J) := ⟨this⟩
  exact integral_exp_pos h.int

lemma away_int (h : Density J φ) (x : ℝ) (k : ℕ) (hk : k ≤ 2) : IntegrableOn (fun y => (x - y) ^ k * exp (φ y)) J := by
  have i0 := h.moments 0
  have i1 := h.moments 1
  have i2 := h.moments 2
  interval_cases k
  · simpa using i0
  · refine ((i0.const_mul x).sub i1).congr (Eventually.of_forall fun y => ?_); simp only [Pi.sub_apply]; ring
  · refine (((i0.const_mul (x ^ 2)).sub (i1.const_mul (2 * x))).add i2).congr (Eventually.of_forall fun y => ?_); simp only [Pi.sub_apply, Pi.add_apply]; ring

/-- **The second moment of the distance to a point above.** It is at most twice the square of the first, and an equality only for an exponential law that runs from that point down without an end. -/
theorem second_moment (h : Density J φ) {x : ℝ} (hx : ∀ y ∈ J, y < x) :
    (∫ y in J, (x - y) ^ 2 * exp (φ y)) * mass φ J ≤ 2 * (∫ y in J, (x - y) * exp (φ y)) ^ 2 ∧
      ((∫ y in J, (x - y) ^ 2 * exp (φ y)) * mass φ J = 2 * (∫ y in J, (x - y) * exp (φ y)) ^ 2 → J = Iio x ∧ ∃ c d, ∀ y ∈ J, φ y = c * y + d) := by
  have c0 := mass_pos h
  set A := mass φ J with hA
  set M₁ := ∫ y in J, (x - y) * exp (φ y) with hM₁
  set M₂ := ∫ y in J, (x - y) ^ 2 * exp (φ y) with hM₂
  have sub : J ⊆ Iio x := hx
  have i1 := away_int h x 1 (by norm_num)
  have i2 := away_int h x 2 le_rfl
  simp only [pow_one] at i1
  have m1 : 0 < M₁ := by
    refine (setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' h.op.measurableSet).2 (Eventually.of_forall fun y hy => mul_nonneg (sub_pos.mpr (hx y hy)).le (exp_pos _).le)) i1).2 ?_
    have : (Function.support fun y => (x - y) * exp (φ y)) ∩ J = J := by
      ext y; refine ⟨fun h => h.2, fun hy => ⟨(mul_pos (sub_pos.mpr (hx y hy)) (exp_pos _)).ne', hy⟩⟩
    rw [this]; exact h.op.measure_pos volume h.ne
  set m := M₁ / A with hm
  have m0 : 0 < m := div_pos m1 c0
  -- the exponential law with the same mass and mean
  set e : ℝ → ℝ := fun y => A / m * exp (-(x - y) / m) with he
  have e0 : ∀ y, 0 < e y := fun y => by positivity
  set f : ℝ → ℝ := J.indicator fun y => exp (φ y) with hf
  have ie : ∀ k, IntegrableOn (fun y => (x - y) ^ k * e y) (Iio x) ∧ ∫ y in Iio x, (x - y) ^ k * e y = A * (k.factorial * m ^ k) := fun k => by
    obtain ⟨j1, j2⟩ := expo_moments x m0 k
    have r : (fun y => (x - y) ^ k * e y) = fun y => A / m * ((x - y) ^ k * exp (-(x - y) / m)) := by funext y; rw [he]; ring
    rw [r]
    refine ⟨j1.const_mul _, ?_⟩
    rw [integral_const_mul, j2, pow_succ]; field_simp
  have jf : ∀ k ≤ 2, IntegrableOn (fun y => (x - y) ^ k * f y) (Iio x) ∧ ∫ y in Iio x, (x - y) ^ k * f y = ∫ y in J, (x - y) ^ k * exp (φ y) := fun k hk => by
    have r : (fun y => (x - y) ^ k * f y) = J.indicator fun y => (x - y) ^ k * exp (φ y) := by
      funext y; by_cases hy : y ∈ J <;> simp [hf, hy]
    rw [r]
    refine ⟨((integrable_indicator_iff h.op.measurableSet).2 (away_int h x k hk)).integrableOn, ?_⟩
    rw [setIntegral_indicator h.op.measurableSet, inter_eq_right.mpr sub]
  -- a polynomial of the difference
  have poly : ∀ c₀ c₁ c₂ : ℝ, IntegrableOn (fun y => (c₀ + c₁ * (x - y) + c₂ * (x - y) ^ 2) * (f y - e y)) (Iio x) ∧
      ∫ y in Iio x, (c₀ + c₁ * (x - y) + c₂ * (x - y) ^ 2) * (f y - e y) = c₂ * (M₂ - 2 * A * m ^ 2) := fun c₀ c₁ c₂ => by
    have d : ∀ k ≤ 2, IntegrableOn (fun y => (x - y) ^ k * (f y - e y)) (Iio x) ∧ ∫ y in Iio x, (x - y) ^ k * (f y - e y) = (∫ y in J, (x - y) ^ k * exp (φ y)) - A * (k.factorial * m ^ k) := fun k hk => by
      obtain ⟨a1, a2⟩ := jf k hk
      obtain ⟨b1, b2⟩ := ie k
      have r : (fun y => (x - y) ^ k * (f y - e y)) = fun y => (x - y) ^ k * f y - (x - y) ^ k * e y := by funext y; ring
      rw [r]; exact ⟨a1.sub b1, by rw [integral_sub a1 b1, a2, b2]⟩
    obtain ⟨d0, d0'⟩ := d 0 (by norm_num)
    obtain ⟨d1, d1'⟩ := d 1 (by norm_num)
    obtain ⟨d2, d2'⟩ := d 2 le_rfl
    have r : (fun y => (c₀ + c₁ * (x - y) + c₂ * (x - y) ^ 2) * (f y - e y)) =
        fun y => (c₀ * ((x - y) ^ 0 * (f y - e y)) + c₁ * ((x - y) ^ 1 * (f y - e y))) + c₂ * ((x - y) ^ 2 * (f y - e y)) := by funext y; ring
    rw [r]
    refine ⟨((d0.const_mul c₀).add (d1.const_mul c₁)).add (d2.const_mul c₂), ?_⟩
    have s1 := integral_add ((d0.const_mul c₀).add (d1.const_mul c₁)) (d2.const_mul c₂)
    have s2 := integral_add (d0.const_mul c₀) (d1.const_mul c₁)
    simp only [Pi.add_apply] at s1 s2
    rw [s1, s2, integral_const_mul, integral_const_mul, integral_const_mul,
      d0', d1', d2']
    have z0 : (∫ y in J, (x - y) ^ 0 * exp (φ y)) = A := by simp [hA, mass]
    have z1 : (∫ y in J, (x - y) ^ 1 * exp (φ y)) = A * m := by
      simp only [pow_one]; rw [← hM₁, hm]; field_simp
    rw [z0, z1, ← hM₂, show ((Nat.factorial 0 : ℕ) : ℝ) = 1 by norm_num [Nat.factorial], show ((Nat.factorial 1 : ℕ) : ℝ) = 1 by norm_num [Nat.factorial],
      show ((Nat.factorial 2 : ℕ) : ℝ) = 2 by norm_num [Nat.factorial]]
    ring
  -- where the density is above the exponential one
  set D := {y ∈ J | log (A / m) - x / m ≤ φ y - 1 / m * y} with hD
  have onD : ∀ y < x, (y ∈ D → 0 ≤ f y - e y) ∧ (y ∉ D → f y - e y < 0) := fun y hy => by
    have ee : e y = exp (log (A / m) - x / m + 1 / m * y) := by
      rw [he]; simp only; rw [exp_add, exp_sub, exp_log (by positivity), show -(x - y) / m = -(x / m) + 1 / m * y by ring, exp_add, exp_neg]; field_simp
    constructor
    · rintro ⟨h1, h2⟩
      rw [hf, indicator_of_mem h1, ee]; exact sub_nonneg.mpr (exp_le_exp.mpr (by linarith))
    · intro hn
      by_cases hJ : y ∈ J
      · have : ¬(log (A / m) - x / m ≤ φ y - 1 / m * y) := fun hc => hn ⟨hJ, hc⟩
        rw [hf, indicator_of_mem hJ, ee]; exact sub_neg.mpr (exp_lt_exp.mpr (by linarith))
      · rw [hf, indicator_of_notMem hJ]; linarith [e0 y]
  have Dc : D.OrdConnected := by
    have lin : ConvexOn ℝ J fun y => 1 / m * y := (convexOn_id h.conc.1).smul (one_div_pos.mpr m0).le
    exact ((h.conc.sub lin).convex_ge _).ordConnected
  -- a polynomial with the other sign
  obtain ⟨c₀, c₁, c₂, hc₂, fin, sign⟩ : ∃ c₀ c₁ c₂ : ℝ, 0 ≤ c₂ ∧ {y | c₀ + c₁ * (x - y) + c₂ * (x - y) ^ 2 = 0}.Finite ∧ ∀ y < x, (c₀ + c₁ * (x - y) + c₂ * (x - y) ^ 2) * (f y - e y) ≤ 0 := by
    rcases D.eq_empty_or_nonempty with hE | hne
    · refine ⟨1, 0, 0, le_rfl, by simp, fun y hy => ?_⟩
      have := (onD y hy).2 (by rw [hE]; exact notMem_empty y)
      linarith
    · have above : BddAbove D := ⟨x, fun y hy => (hx y hy.1).le⟩
      have top := fun y (hy : y ∈ D) => le_csSup above hy
      by_cases hB : BddBelow D
      · have bot := fun y (hy : y ∈ D) => csInf_le hB hy
        refine ⟨(x - sSup D) * (x - sInf D), -((x - sSup D) + (x - sInf D)), 1, zero_le_one, (Set.toFinite {sSup D, sInf D}).subset fun y hy => ?_, fun y hy => ?_⟩
        · have : (y - sSup D) * (y - sInf D) = 0 := by have : _ = _ := hy; linarith
          rcases mul_eq_zero.mp this with h | h
          · exact Or.inl (by linarith)
          · exact Or.inr (by simp only [mem_singleton_iff]; linarith)
        · rw [show (x - sSup D) * (x - sInf D) + -((x - sSup D) + (x - sInf D)) * (x - y) + 1 * (x - y) ^ 2 = (y - sSup D) * (y - sInf D) by ring]
          by_cases hy' : y ∈ D
          · exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg (by linarith [top y hy']) (by linarith [bot y hy'])) ((onD y hy).1 hy')
          · refine mul_nonpos_of_nonneg_of_nonpos ?_ ((onD y hy).2 hy').le
            by_contra hneg
            have hneg := not_le.mp hneg
            have g : sInf D < y ∧ y < sSup D := by
              rcases mul_neg_iff.mp hneg with ⟨a1, a2⟩ | ⟨a1, a2⟩
              · obtain ⟨w, hw⟩ := hne
                linarith [bot w hw, top w hw]
              · exact ⟨by linarith, by linarith⟩
            obtain ⟨u, hu, hu'⟩ := exists_lt_of_csInf_lt hne g.1
            obtain ⟨v, hv, hv'⟩ := exists_lt_of_lt_csSup hne g.2
            exact hy' (Dc.out hu hv ⟨hu'.le, hv'.le⟩)
      · refine ⟨x - sSup D, -1, 0, le_rfl, (Set.toFinite {sSup D}).subset fun y hy => ?_, fun y hy => ?_⟩
        · have : _ = _ := hy
          simp only [mem_singleton_iff]; linarith
        · rw [show x - sSup D + -1 * (x - y) + 0 * (x - y) ^ 2 = y - sSup D by ring]
          by_cases hy' : y ∈ D
          · exact mul_nonpos_of_nonpos_of_nonneg (by linarith [top y hy']) ((onD y hy).1 hy')
          · refine mul_nonpos_of_nonneg_of_nonpos ?_ ((onD y hy).2 hy').le
            by_contra hneg
            obtain ⟨v, hv, hv'⟩ := exists_lt_of_lt_csSup hne (show y < sSup D by linarith)
            obtain ⟨u, hu, hu'⟩ := not_bddBelow_iff.mp hB y
            exact hy' (Dc.out hu hv ⟨hu'.le, hv'.le⟩)
  obtain ⟨pi, pv⟩ := poly c₀ c₁ c₂
  have neg : 0 ≤ᵐ[volume.restrict (Iio x)] fun y => -((c₀ + c₁ * (x - y) + c₂ * (x - y) ^ 2) * (f y - e y)) :=
    (ae_restrict_iff' measurableSet_Iio).2 (Eventually.of_forall fun y hy => neg_nonneg.mpr (sign y hy))
  have total : 0 ≤ -(c₂ * (M₂ - 2 * A * m ^ 2)) := by rw [← pv, ← integral_neg]; exact integral_nonneg_of_ae neg
  -- if nothing is lost the two are the same
  have same : c₂ * (M₂ - 2 * A * m ^ 2) = 0 → ∀ᵐ y ∂volume.restrict (Iio x), f y = e y := fun h0 => by
    have z := (integral_eq_zero_iff_of_nonneg_ae neg pi.neg).1 (by rw [show (∫ y in Iio x, -((c₀ + c₁ * (x - y) + c₂ * (x - y) ^ 2) * (f y - e y))) = -(c₂ * (M₂ - 2 * A * m ^ 2)) by rw [integral_neg, pv], h0, neg_zero])
    have off : ∀ᵐ y ∂volume.restrict (Iio x), ¬(c₀ + c₁ * (x - y) + c₂ * (x - y) ^ 2 = 0) :=
      ae_restrict_of_ae (measure_eq_zero_iff_ae_notMem.mp (fin.measure_zero volume))
    filter_upwards [z, off] with y h1 h2
    have h1 : -((c₀ + c₁ * (x - y) + c₂ * (x - y) ^ 2) * (f y - e y)) = 0 := h1
    exact sub_eq_zero.mp ((mul_eq_zero.mp (neg_eq_zero.mp h1)).resolve_left h2)
  have M1 : M₁ = A * m := by rw [hm]; field_simp
  have back : M₂ - 2 * A * m ^ 2 = 0 → c₂ * (M₂ - 2 * A * m ^ 2) = 0 := fun h => by rw [h, mul_zero]
  have key : M₂ ≤ 2 * A * m ^ 2 := by
    rcases hc₂.eq_or_lt with e2 | e2
    · have s := same (by rw [← e2, zero_mul])
      have : ∫ y in Iio x, (x - y) ^ 2 * f y = ∫ y in Iio x, (x - y) ^ 2 * e y := integral_congr_ae (s.mono fun y hy => by simp only; rw [hy])
      rw [(jf 2 le_rfl).2, (ie 2).2, ← hM₂] at this
      rw [this, show ((Nat.factorial 2 : ℕ) : ℝ) = 2 by norm_num [Nat.factorial]]; linarith
    · by_contra hc
      nlinarith [mul_pos e2 (show 0 < M₂ - 2 * A * m ^ 2 by linarith)]
  refine ⟨by rw [M1]; nlinarith, fun heq => ?_⟩
  have s := same (back (by rw [M1] at heq; exact mul_right_cancel₀ c0.ne' (by linarith)))
  rw [ae_restrict_iff' measurableSet_Iio] at s
  have some : ∀ {u v}, u < v → v ≤ x → ∃ y, u < y ∧ y < v ∧ y ∈ J := fun {u v} huv hv => by
    by_contra hno
    push Not at hno
    have : volume (Ioo u v) = 0 := by
      refine measure_mono_null (fun y hy => ?_) s
      have hyx : y < x := hy.2.trans_le hv
      have : f y = 0 := indicator_of_notMem (hno y hy.1 hy.2) _
      simp only [mem_compl_iff, mem_setOf_eq, not_forall]
      exact ⟨hyx, by rw [this]; exact (e0 y).ne⟩
    rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at this
    linarith
  have whole : J = Iio x := by
    refine Subset.antisymm sub fun y hy => ?_
    obtain ⟨u, -, h2, h3⟩ := some (show y - 1 < y by linarith) (le_of_lt hy)
    obtain ⟨v, h4, -, h5⟩ := some (show y < x from hy) le_rfl
    exact h.oc.out h3 h5 ⟨h2.le, h4.le⟩
  refine ⟨whole, 1 / m, log (A / m) - x / m, fun y hy => ?_⟩
  have eq := Measure.eqOn_open_of_ae_eq (μ := volume) (U := J) (f := fun y => exp (φ y)) (g := e)
    ((ae_restrict_iff' h.op.measurableSet).2 (s.mono fun y hy hyJ => by have := hy (hx y hyJ); rwa [hf, indicator_of_mem hyJ] at this)) h.op (continuous_exp.comp_continuousOn h.cont)
    (Continuous.continuousOn (by rw [he]; fun_prop)) hy
  have eq : exp (φ y) = A / m * exp (-(x - y) / m) := eq
  have := congrArg log eq
  rw [log_exp, log_mul (by positivity) (exp_pos _).ne', log_exp] at this
  rw [this]; ring

end Surpyval.CountingPeaksSpread

#print axioms Surpyval.CountingPeaksSpread.second_moment
