import SurpyvalProofs.CeilingParts

/-!
# The law of a stretch, moved in two directions

`P` is a law, `f` and `y` two variables with the mean 0 under it. The moved law at `(d, e)` has the density `exp (d f + e y)` over `P`, but for a constant. In a box `lo ≤ d ≤ hi`, `|e| ≤ p` with `(0, 0)` in it:

* `mo_le_corner`: the integral of `exp (d f + e y) g`, for `g ≥ 0`, is at most the highest of the four at the corners;
* `one_le_mo`: that of `exp (d f + e y)` is at least 1;
* `Box.cube_f`, `Box.cube_y`: so numbers from the corners bound the third absolute central moments of `f` and `y` under every moved law of the box;
* `third_le`: and these bound every joint third cumulant.

This is the part "Bounds over the piece" of Theorem 13 of `docs/proofs/counting_peaks.rst`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The integral of `f ^ i * y ^ j` times `exp (d f + e y)`, the density of the moved law but for a constant. -/
noncomputable def mo (P : Measure Ω) (f y : Ω → ℝ) (i j : ℕ) (d e : ℝ) : ℝ := ∫ w, exp (d * f w + e * y w) * (f w ^ i * y w ^ j) ∂P

/-- The mean of `f ^ i * y ^ j` under the moved law. -/
noncomputable def mean (P : Measure Ω) (f y : Ω → ℝ) (i j : ℕ) (d e : ℝ) : ℝ := mo P f y i j d e / mo P f y 0 0 d e

/-- What bounds all the products of up to three of `f` and `y`. -/
def wide (f y : Ω → ℝ) (w : Ω) : ℝ := 1 + f w ^ 4 + y w ^ 4

/-- A law and two variables, with what is asked for at the four corners of a box: that the integrals are there, and bounds of them. -/
structure Box (P : Measure Ω) (f y : Ω → ℝ) (lo hi p a2 a4 b2 b4 : ℝ) : Prop where
  prob : IsProbabilityMeasure P
  mf : Measurable f
  my : Measurable y
  f0 : ∫ w, f w ∂P = 0
  y0 : ∫ w, y w ∂P = 0
  lo0 : lo ≤ 0
  hi0 : 0 ≤ hi
  p0 : 0 < p
  there : ∀ d ∈ ({lo, hi} : Set ℝ), ∀ e ∈ ({-p, p} : Set ℝ), Integrable (fun w => exp (d * f w + e * y w) * wide f y w) P
  hf2 : ∀ d ∈ ({lo, hi} : Set ℝ), ∀ e ∈ ({-p, p} : Set ℝ), mo P f y 2 0 d e ≤ a2
  hf4 : ∀ d ∈ ({lo, hi} : Set ℝ), ∀ e ∈ ({-p, p} : Set ℝ), mo P f y 4 0 d e ≤ a4
  hy2 : ∀ d ∈ ({lo, hi} : Set ℝ), ∀ e ∈ ({-p, p} : Set ℝ), mo P f y 0 2 d e ≤ b2
  hy4 : ∀ d ∈ ({lo, hi} : Set ℝ), ∀ e ∈ ({-p, p} : Set ℝ), mo P f y 0 4 d e ≤ b4

lemma exp_mix (a b : ℝ) {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) : exp ((1 - t) * a + t * b) ≤ (1 - t) * exp a + t * exp b := by
  have := convexOn_exp.2 (mem_univ a) (mem_univ b) (sub_nonneg.mpr h1) h0 (by ring)
  simpa using this

lemma mix_of_mem {lo hi d : ℝ} (h : d ∈ Icc lo hi) : ∃ t, 0 ≤ t ∧ t ≤ 1 ∧ d = (1 - t) * lo + t * hi := by
  rcases (h.1.trans h.2).eq_or_lt with e | e
  · exact ⟨0, le_rfl, zero_le_one, by linarith [h.1, h.2]⟩
  · refine ⟨(d - lo) / (hi - lo), div_nonneg (by linarith [h.1]) (by linarith), (div_le_one (by linarith)).mpr (by linarith [h.2]), ?_⟩
    have : hi - lo ≠ 0 := by linarith
    field_simp; ring

/-- At a point of the box the density is at most one mix of those at the corners, the same for all `f` and `y`. -/
lemma corner_mix {lo hi p d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) : ∃ s t : ℝ, 0 ≤ s ∧ s ≤ 1 ∧ 0 ≤ t ∧ t ≤ 1 ∧ ∀ x z : ℝ,
    exp (d * x + e * z) ≤ (1 - s) * ((1 - t) * exp (lo * x + -p * z) + t * exp (lo * x + p * z)) +
      s * ((1 - t) * exp (hi * x + -p * z) + t * exp (hi * x + p * z)) := by
  obtain ⟨s, s0, s1, rfl⟩ := mix_of_mem hd
  obtain ⟨t, t0, t1, rfl⟩ := mix_of_mem he
  refine ⟨s, t, s0, s1, t0, t1, fun x z => ?_⟩
  have k := exp_mix (lo * x + ((1 - t) * -p + t * p) * z) (hi * x + ((1 - t) * -p + t * p) * z) s0 s1
  have k1 := exp_mix (lo * x + -p * z) (lo * x + p * z) t0 t1
  have k2 := exp_mix (hi * x + -p * z) (hi * x + p * z) t0 t1
  rw [show (1 - t) * (lo * x + -p * z) + t * (lo * x + p * z) = lo * x + ((1 - t) * -p + t * p) * z by ring] at k1
  rw [show (1 - t) * (hi * x + -p * z) + t * (hi * x + p * z) = hi * x + ((1 - t) * -p + t * p) * z by ring] at k2
  rw [show (1 - s) * (lo * x + ((1 - t) * -p + t * p) * z) + s * (hi * x + ((1 - t) * -p + t * p) * z) =
    ((1 - s) * lo + s * hi) * x + ((1 - t) * -p + t * p) * z by ring] at k
  exact k.trans (add_le_add (mul_le_mul_of_nonneg_left k1 (sub_nonneg.mpr s1)) (mul_le_mul_of_nonneg_left k2 s0))

/-- The sum of the four densities at the corners. -/
noncomputable def corners (f y : Ω → ℝ) (lo hi p : ℝ) (w : Ω) : ℝ :=
  exp (lo * f w + -p * y w) + exp (lo * f w + p * y w) + (exp (hi * f w + -p * y w) + exp (hi * f w + p * y w))

omit [MeasurableSpace Ω] in
lemma le_corners (f y : Ω → ℝ) {lo hi p d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) (w : Ω) :
    exp (d * f w + e * y w) ≤ corners f y lo hi p w := by
  obtain ⟨s, t, s0, s1, t0, t1, h⟩ := corner_mix hd he
  refine (h (f w) (y w)).trans ?_
  have q1 := exp_pos (lo * f w + -p * y w)
  have q2 := exp_pos (lo * f w + p * y w)
  have q3 := exp_pos (hi * f w + -p * y w)
  have q4 := exp_pos (hi * f w + p * y w)
  have m : ∀ {r a b : ℝ}, 0 ≤ r → r ≤ 1 → 0 < a → 0 < b → (1 - r) * a + r * b ≤ a + b := fun h0 h1 ha hb => by nlinarith
  have m' : ∀ {r a b : ℝ}, 0 ≤ r → r ≤ 1 → 0 ≤ a → 0 ≤ b → 0 ≤ (1 - r) * a + r * b := fun h0 h1 ha hb =>
    add_nonneg (mul_nonneg (by linarith) ha) (mul_nonneg h0 hb)
  have a1 := m t0 t1 q1 q2
  have a2 := m t0 t1 q3 q4
  have b1 := m' t0 t1 q1.le q2.le
  have b2 := m' t0 t1 q3.le q4.le
  unfold corners
  nlinarith

variable {P : Measure Ω} {f y : Ω → ℝ} {lo hi p a2 a4 b2 b4 : ℝ}

lemma wide_bound (a b : ℝ) {i j : ℕ} (h : i + j ≤ 4) : |a ^ i * b ^ j| ≤ 1 + a ^ 4 + b ^ 4 := by
  set m := max 1 (max |a| |b|)
  have hm : 1 ≤ m := le_max_left _ _
  have ha : |a| ≤ m := (le_max_left _ _).trans (le_max_right _ _)
  have hb : |b| ≤ m := (le_max_right _ _).trans (le_max_right _ _)
  have h1 : |a ^ i * b ^ j| ≤ m ^ 4 := by
    rw [abs_mul, abs_pow, abs_pow]
    calc |a| ^ i * |b| ^ j ≤ m ^ i * m ^ j := mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) ha i) (pow_le_pow_left₀ (abs_nonneg _) hb j) (by positivity) (by positivity)
      _ = m ^ (i + j) := (pow_add _ _ _).symm
      _ ≤ m ^ 4 := pow_le_pow_right₀ hm h
  have a4 : |a| ^ 4 = a ^ 4 := Even.pow_abs (by decide) a
  have b4 : |b| ^ 4 = b ^ 4 := Even.pow_abs (by decide) b
  have ha0 : 0 ≤ a ^ 4 := by positivity
  have hb0 : 0 ≤ b ^ 4 := by positivity
  refine h1.trans ?_
  rcases max_choice 1 (max |a| |b|) with e | e
  · rw [show m = 1 from e]; linarith
  · rcases max_choice |a| |b| with e' | e' <;> rw [show m = _ from e.trans e'] <;> linarith

lemma int3 {a b c : Ω → ℝ} (ha : Integrable a P) (hb : Integrable b P) (hc : Integrable c P) :
    ∫ w, (a w + b w + c w) ∂P = ∫ w, a w ∂P + ∫ w, b w ∂P + ∫ w, c w ∂P :=
  (integral_add (ha.add hb) hc).trans (congrArg (· + _) (integral_add ha hb))

lemma int4 {a b c d : Ω → ℝ} (ha : Integrable a P) (hb : Integrable b P) (hc : Integrable c P) (hd : Integrable d P) :
    ∫ w, ((a w + b w) + (c w + d w)) ∂P = (∫ w, a w ∂P + ∫ w, b w ∂P) + (∫ w, c w ∂P + ∫ w, d w ∂P) :=
  (integral_add (ha.add hb) (hc.add hd)).trans (congrArg₂ (· + ·) (integral_add ha hb) (integral_add hc hd))

namespace Box

variable (B : Box P f y lo hi p a2 a4 b2 b4)
include B

lemma measurable_exp (d e : ℝ) : Measurable fun w => exp (d * f w + e * y w) :=
  ((B.mf.const_mul d).add (B.my.const_mul e)).exp

lemma corners_there : Integrable (fun w => corners f y lo hi p w * wide f y w) P := by
  have h1 := (B.there lo (by simp) (-p) (by simp)).add (B.there lo (by simp) p (by simp))
  have h2 := (B.there hi (by simp) (-p) (by simp)).add (B.there hi (by simp) p (by simp))
  refine (h1.add h2).congr (Eventually.of_forall fun w => ?_)
  simp only [Pi.add_apply, corners]; ring

lemma there_any {g : Ω → ℝ} (hg : Measurable g) (hw : ∀ w, |g w| ≤ wide f y w) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) :
    Integrable (fun w => exp (d * f w + e * y w) * g w) P := by
  refine B.corners_there.mono' ((B.measurable_exp d e).mul hg).aestronglyMeasurable (Eventually.of_forall fun w => ?_)
  rw [norm_eq_abs, abs_mul, abs_of_pos (exp_pos _)]
  exact mul_le_mul (le_corners f y hd he w) (hw w) (abs_nonneg _) ((exp_pos _).le.trans (le_corners f y hd he w))

lemma meas_ij (i j : ℕ) : Measurable fun w => f w ^ i * y w ^ j := (B.mf.pow_const i).mul (B.my.pow_const j)

lemma there_box {i j : ℕ} (hij : i + j ≤ 4) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) :
    Integrable (fun w => exp (d * f w + e * y w) * (f w ^ i * y w ^ j)) P :=
  B.there_any (B.meas_ij i j) (fun w => wide_bound (f w) (y w) hij) hd he

/-- The integral at a point of the box is at most the highest at a corner. -/
lemma mo_le_corner {i j : ℕ} (hij : i + j ≤ 4) (h0 : ∀ w, 0 ≤ f w ^ i * y w ^ j) {c : ℝ}
    (hc : ∀ d ∈ ({lo, hi} : Set ℝ), ∀ e ∈ ({-p, p} : Set ℝ), mo P f y i j d e ≤ c) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) :
    mo P f y i j d e ≤ c := by
  obtain ⟨s, t, s0, s1, t0, t1, h⟩ := corner_mix hd he
  have hl : lo ∈ Icc lo hi := ⟨le_rfl, B.lo0.trans B.hi0⟩
  have hh : hi ∈ Icc lo hi := ⟨B.lo0.trans B.hi0, le_rfl⟩
  have pm : -p ≤ p := by linarith [B.p0]
  have hn : -p ∈ Icc (-p) p := ⟨le_rfl, pm⟩
  have hp : p ∈ Icc (-p) p := ⟨pm, le_rfl⟩
  have i1 := (B.there_box hij hl hn).const_mul ((1 - s) * (1 - t))
  have i2 := (B.there_box hij hl hp).const_mul ((1 - s) * t)
  have i3 := (B.there_box hij hh hn).const_mul (s * (1 - t))
  have i4 := (B.there_box hij hh hp).const_mul (s * t)
  have key : mo P f y i j d e ≤ ∫ w, (((1 - s) * (1 - t) * (exp (lo * f w + -p * y w) * (f w ^ i * y w ^ j)) + (1 - s) * t * (exp (lo * f w + p * y w) * (f w ^ i * y w ^ j))) +
      (s * (1 - t) * (exp (hi * f w + -p * y w) * (f w ^ i * y w ^ j)) + s * t * (exp (hi * f w + p * y w) * (f w ^ i * y w ^ j)))) ∂P := by
    refine integral_mono (B.there_box hij hd he) ((i1.add i2).add (i3.add i4)) fun w => ?_
    refine (mul_le_mul_of_nonneg_right (h (f w) (y w)) (h0 w)).trans (le_of_eq (by ring))
  rw [int4 i1 i2 i3 i4, integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul] at key
  have c1 := hc lo (by simp) (-p) (by simp)
  have c2 := hc lo (by simp) p (by simp)
  have c3 := hc hi (by simp) (-p) (by simp)
  have c4 := hc hi (by simp) p (by simp)
  unfold mo at c1 c2 c3 c4
  have s' := sub_nonneg.mpr s1
  have t' := sub_nonneg.mpr t1
  refine key.trans ((add_le_add (add_le_add (mul_le_mul_of_nonneg_left c1 (mul_nonneg s' t')) (mul_le_mul_of_nonneg_left c2 (mul_nonneg s' t0)))
    (add_le_add (mul_le_mul_of_nonneg_left c3 (mul_nonneg s0 t')) (mul_le_mul_of_nonneg_left c4 (mul_nonneg s0 t0)))).trans (le_of_eq (by ring)))

lemma mem0 : (0:ℝ) ∈ Icc lo hi ∧ (0:ℝ) ∈ Icc (-p) p := ⟨⟨B.lo0, B.hi0⟩, by linarith [B.p0], B.p0.le⟩

lemma at0 {i j : ℕ} (hij : i + j ≤ 4) : Integrable (fun w => f w ^ i * y w ^ j) P := by
  have := B.there_box hij B.mem0.1 B.mem0.2
  simpa using this

/-- By Jensen's inequality, or `1 + x ≤ exp x`. -/
lemma one_le_mo {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) : 1 ≤ mo P f y 0 0 d e := by
  have := B.prob
  have i1 : Integrable f P := by simpa using B.at0 (i := 1) (j := 0) (by norm_num)
  have i2 : Integrable y P := by simpa using B.at0 (i := 0) (j := 1) (by norm_num)
  have hi' := ((i1.const_mul d).add (i2.const_mul e)).add (integrable_const (1:ℝ))
  have key : ∫ w, (d * f w + e * y w + 1) ∂P ≤ mo P f y 0 0 d e := by
    refine integral_mono hi' (B.there_box (by norm_num) hd he) fun w => ?_
    simp only [pow_zero, mul_one]; exact add_one_le_exp _
  rw [int3 (i1.const_mul d) (i2.const_mul e) (integrable_const (1:ℝ)), integral_const_mul, integral_const_mul, B.f0, B.y0] at key
  simpa using key

/-- So a mean of what is not below 0 is at most the highest at a corner. -/
lemma mean_le_corner {i j : ℕ} (hij : i + j ≤ 4) (h0 : ∀ w, 0 ≤ f w ^ i * y w ^ j) {c : ℝ}
    (hc : ∀ d ∈ ({lo, hi} : Set ℝ), ∀ e ∈ ({-p, p} : Set ℝ), mo P f y i j d e ≤ c) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Icc (-p) p) :
    mean P f y i j d e ≤ c := by
  have h1 := B.one_le_mo hd he
  have h2 := B.mo_le_corner hij h0 hc hd he
  have h3 : 0 ≤ mo P f y i j d e := integral_nonneg fun w => mul_nonneg (exp_pos _).le (h0 w)
  exact (div_le_self h3 h1).trans h2

/-! ### The slopes of the integrals -/

lemma contOn_mo_d {i j : ℕ} (hij : i + j ≤ 4) {e : ℝ} (he : e ∈ Icc (-p) p) :
    ContinuousOn (fun d => mo P f y i j d e) (Icc lo hi) := by
  refine continuousOn_of_dominated (bound := fun w => corners f y lo hi p w * wide f y w)
    (fun d _ => ((B.measurable_exp d e).mul (B.meas_ij i j)).aestronglyMeasurable) (fun d hd => Eventually.of_forall fun w => ?_) B.corners_there
    (Eventually.of_forall fun w => by fun_prop)
  rw [norm_eq_abs, abs_mul, abs_of_pos (exp_pos _)]
  exact mul_le_mul (le_corners f y hd he w) (wide_bound _ _ hij) (abs_nonneg _) ((exp_pos _).le.trans (le_corners f y hd he w))

lemma contOn_mo_e {i j : ℕ} (hij : i + j ≤ 4) {d : ℝ} (hd : d ∈ Icc lo hi) :
    ContinuousOn (fun e => mo P f y i j d e) (Icc (-p) p) := by
  refine continuousOn_of_dominated (bound := fun w => corners f y lo hi p w * wide f y w)
    (fun e _ => ((B.measurable_exp d e).mul (B.meas_ij i j)).aestronglyMeasurable) (fun e he => Eventually.of_forall fun w => ?_) B.corners_there
    (Eventually.of_forall fun w => by fun_prop)
  rw [norm_eq_abs, abs_mul, abs_of_pos (exp_pos _)]
  exact mul_le_mul (le_corners f y hd he w) (wide_bound _ _ hij) (abs_nonneg _) ((exp_pos _).le.trans (le_corners f y hd he w))

lemma deriv_mo_d {i j : ℕ} (hij : i + j ≤ 3) {d e : ℝ} (hd : d ∈ Ioo lo hi) (he : e ∈ Icc (-p) p) :
    HasDerivAt (fun d => mo P f y i j d e) (mo P f y (i + 1) j d e) d := by
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (bound := fun w => corners f y lo hi p w * wide f y w)
    (F := fun d w => exp (d * f w + e * y w) * (f w ^ i * y w ^ j)) (F' := fun d w => exp (d * f w + e * y w) * (f w ^ (i + 1) * y w ^ j))
    (Ioo_mem_nhds hd.1 hd.2) (Eventually.of_forall fun d => ((B.measurable_exp d e).mul (B.meas_ij i j)).aestronglyMeasurable)
    (B.there_box (by omega) (Ioo_subset_Icc_self hd) he) ((B.measurable_exp d e).mul (B.meas_ij _ _)).aestronglyMeasurable
    (Eventually.of_forall fun w x hx => ?_) B.corners_there (Eventually.of_forall fun w x _ => ?_)).2
  · rw [norm_eq_abs, abs_mul, abs_of_pos (exp_pos _)]
    have := le_corners f y (Ioo_subset_Icc_self hx) he w
    exact mul_le_mul this (wide_bound _ _ (by omega)) (abs_nonneg _) ((exp_pos _).le.trans this)
  · have h := ((((hasDerivAt_id x).mul_const (f w)).add_const (e * y w)).exp).mul_const (f w ^ i * y w ^ j)
    exact h.congr_deriv (by simp only [id, pow_succ]; ring)

lemma deriv_mo_e {i j : ℕ} (hij : i + j ≤ 3) {d e : ℝ} (hd : d ∈ Icc lo hi) (he : e ∈ Ioo (-p) p) :
    HasDerivAt (fun e => mo P f y i j d e) (mo P f y i (j + 1) d e) e := by
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (bound := fun w => corners f y lo hi p w * wide f y w)
    (F := fun e w => exp (d * f w + e * y w) * (f w ^ i * y w ^ j)) (F' := fun e w => exp (d * f w + e * y w) * (f w ^ i * y w ^ (j + 1)))
    (Ioo_mem_nhds he.1 he.2) (Eventually.of_forall fun e => ((B.measurable_exp d e).mul (B.meas_ij i j)).aestronglyMeasurable)
    (B.there_box (by omega) hd (Ioo_subset_Icc_self he)) ((B.measurable_exp d e).mul (B.meas_ij _ _)).aestronglyMeasurable
    (Eventually.of_forall fun w x hx => ?_) B.corners_there (Eventually.of_forall fun w x _ => ?_)).2
  · rw [norm_eq_abs, abs_mul, abs_of_pos (exp_pos _)]
    have := le_corners f y hd (Ioo_subset_Icc_self hx) w
    exact mul_le_mul this (wide_bound _ _ (by omega)) (abs_nonneg _) ((exp_pos _).le.trans this)
  · have h := ((((hasDerivAt_id x).mul_const (y w)).const_add (d * f w)).exp).mul_const (f w ^ i * y w ^ j)
    exact h.congr_deriv (by simp only [id, pow_succ]; ring)

end Box

end Surpyval

#print axioms Surpyval.Box.deriv_mo_e
#print axioms Surpyval.Box.mean_le_corner
