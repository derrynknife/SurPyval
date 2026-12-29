import Mathlib

/-!
# Regression with a free baseline: Lemma B, a climb that arrives

`docs/proofs/semiparametric.rst`, "The two parts that every concave case shares". `D` is a closed convex set, `f` is finite on the open set `U` (minus infinity off it) with the gradient `g`, which is continuously differentiable, and `f` is concave on
`D ∩ U`. The points as good as the start are a closed and bounded set `K`. A step goes from `x` to the point of `D` nearest to `x + s • g x`, with `s` halved from 1 until the gain is at least `‖step‖ ^ 2 / (4 s)`.

* `lemmaB_step`: the halving ends;
* `lemmaB_values`: the values tend to the highest one;
* `lemmaB_arrives`: the points tend to the highest point, where there is only one.
-/

open Filter Topology Set

namespace Surpyval.SemiparametricClimb

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {D U : Set E} {f : E → ℝ} {g : E → E} {x₀ : E}

/-- `y` is the point of `D` nearest to `v`. -/
def IsNearest (D : Set E) (v y : E) : Prop := y ∈ D ∧ ∀ z ∈ D, ‖v - y‖ ≤ ‖v - z‖

/-- The gain is enough for a step of the length `s`. -/
def Enough (U : Set E) (f : E → ℝ) (x : E) (s : ℝ) (y : E) : Prop := y ∈ U ∧ f x + ‖y - x‖ ^ 2 / (4 * s) ≤ f y

/-- One step: `s` is the first of 1, 1/2, 1/4, ... that is enough. -/
def Step (D U : Set E) (f : E → ℝ) (g : E → E) (x y : E) : Prop :=
  ∃ j : ℕ, IsNearest D (x + (1 / 2 : ℝ) ^ j • g x) y ∧ Enough U f x ((1 / 2) ^ j) y ∧ ∀ i < j, ∀ y', IsNearest D (x + (1 / 2 : ℝ) ^ i • g x) y' → ¬Enough U f x ((1 / 2) ^ i) y'

/-- The points of `D` as good as the start. -/
def Good (D U : Set E) (f : E → ℝ) (x₀ : E) : Set E := {x | x ∈ D ∧ x ∈ U ∧ f x₀ ≤ f x}

/-- What is asked of the function. -/
structure Climbs (D U : Set E) (f : E → ℝ) (g : E → E) (x₀ : E) : Prop where
  closed : IsClosed D
  convex : Convex ℝ D
  isOpen : IsOpen U
  grad : ∀ x ∈ U, HasGradientAt f (g x) x
  smooth : ContDiffOn ℝ 1 g U
  concave : ConcaveOn ℝ (D ∩ U) f
  start : x₀ ∈ D ∧ x₀ ∈ U
  compact : IsCompact (Good D U f x₀)

omit [FiniteDimensional ℝ E] in
/-- The nearest point of a convex set is on the near side of every point of it. -/
lemma nearest_side (hD : Convex ℝ D) {v y : E} (h : IsNearest D v y) {z : E} (hz : z ∈ D) : inner ℝ (v - y) (z - y) ≤ 0 := by
  by_contra hc
  push Not at hc
  have key : ∀ t ∈ Ioc (0:ℝ) 1, 2 * inner ℝ (v - y) (z - y) ≤ t * ‖z - y‖ ^ 2 := fun t ht => by
    have h1 : y + t • (z - y) ∈ D := by
      have := hD h.1 hz (by linarith [ht.2] : 0 ≤ 1 - t) ht.1.le (by ring)
      convert this using 1; module
    have h2 := h.2 _ h1
    have h3 : ‖v - (y + t • (z - y))‖ ^ 2 = ‖v - y‖ ^ 2 - 2 * (t * inner ℝ (v - y) (z - y)) + t ^ 2 * ‖z - y‖ ^ 2 := by
      rw [show v - (y + t • (z - y)) = (v - y) - t • (z - y) by abel, norm_sub_sq_real, inner_smul_right, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
    have h4 : ‖v - y‖ ^ 2 ≤ ‖v - (y + t • (z - y))‖ ^ 2 := pow_le_pow_left₀ (norm_nonneg _) h2 2
    rw [h3] at h4
    have := ht.1
    nlinarith
  have h1 := key (min 1 (inner ℝ (v - y) (z - y) / (‖z - y‖ ^ 2 + 1))) ⟨lt_min one_pos (by positivity), min_le_left _ _⟩
  have h2 : min 1 (inner ℝ (v - y) (z - y) / (‖z - y‖ ^ 2 + 1)) * ‖z - y‖ ^ 2 ≤ inner ℝ (v - y) (z - y) := by
    refine (mul_le_mul_of_nonneg_right (min_le_right _ _) (sq_nonneg _)).trans ?_
    rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith [sq_nonneg ‖z - y‖]
  linarith

lemma nearest_exists (hD : IsClosed D) (hne : D.Nonempty) (v : E) : ∃ y, IsNearest D v y := by
  obtain ⟨y, hy, hd⟩ := hD.exists_infDist_eq_dist hne v
  refine ⟨y, hy, fun z hz => ?_⟩
  have := Metric.infDist_le_dist_of_mem (x := v) hz
  rwa [hd, dist_eq_norm, dist_eq_norm] at this

lemma line_deriv {x v : E} {t : ℝ} (h : HasGradientAt f (g (x + t • v)) (x + t • v)) : HasDerivAt (fun t : ℝ => f (x + t • v)) (inner ℝ (g (x + t • v)) v) t := by
  have h2 : HasDerivAt (fun t : ℝ => x + t • v) v t := by simpa using ((hasDerivAt_id t).smul_const v).const_add x
  have h3 := h.hasFDerivAt.comp_hasDerivAt t h2
  rw [InnerProductSpace.toDual_apply_apply] at h3
  exact h3

/-- A concave function is below its tangent. -/
lemma below_tangent (hc : ConcaveOn ℝ (D ∩ U) f) {a z : E} (ha : a ∈ D ∩ U) (hz : z ∈ D ∩ U) (hg : HasGradientAt f (g a) a) : f z ≤ f a + inner ℝ (g a) (z - a) := by
  have conc : ConcaveOn ℝ (Icc 0 1) (f ∘ AffineMap.lineMap (k := ℝ) a z) := by
    refine (hc.comp_affineMap (AffineMap.lineMap (k := ℝ) a z)).subset (fun t ht => ?_) (convex_Icc 0 1)
    exact hc.1.lineMap_mem ha hz ht
  have d : HasDerivAt (f ∘ AffineMap.lineMap (k := ℝ) a z) (inner ℝ (g a) (z - a)) 0 := by
    have h1 : HasDerivAt (fun t : ℝ => f (a + t • (z - a))) (inner ℝ (g (a + (0:ℝ) • (z - a))) (z - a)) 0 := line_deriv (by simpa using hg)
    rw [zero_smul, add_zero] at h1
    refine h1.congr_of_eventuallyEq (.of_forall fun t => ?_)
    simp only [Function.comp_apply, AffineMap.lineMap_apply_module']; rw [add_comm]
  have h5 := conc.slope_le_of_hasDerivAt (by simp) (by simp) one_pos d
  rw [slope_def_field] at h5
  simp only [Function.comp_apply, AffineMap.lineMap_apply_one, AffineMap.lineMap_apply_zero, sub_zero, div_one] at h5
  linarith

/-- Near the good points the function is above a parabola: one radius, one curvature and one bound of the slopes for all of them. -/
lemma parabola (h : Climbs D U f g x₀) : ∃ r > 0, ∃ L > 0, ∃ G > 0, ∀ x ∈ Good D U f x₀, ‖g x‖ ≤ G ∧ ∀ v, ‖v‖ ≤ r → x + v ∈ U ∧ f x + inner ℝ (g x) v - L / 2 * ‖v‖ ^ 2 ≤ f (x + v) := by
  obtain ⟨r, hr, hrU⟩ := h.compact.exists_cthickening_subset_open h.isOpen fun x hx => hx.2.1
  have hT : IsCompact (Metric.cthickening r (Good D U f x₀)) := h.compact.cthickening
  have hd : ContinuousOn (fderiv ℝ g) U := h.smooth.continuousOn_fderiv_of_isOpen h.isOpen le_rfl
  obtain ⟨L, hL⟩ := hT.exists_bound_of_continuousOn (hd.mono hrU)
  obtain ⟨G, hG⟩ := h.compact.exists_bound_of_continuousOn (h.smooth.continuousOn.mono fun x hx => hx.2.1)
  refine ⟨r, hr, |L| + 1, by positivity, |G| + 1, by positivity, fun x hx => ⟨(hG x hx).trans ((le_abs_self G).trans (by linarith)), fun v hv => ?_⟩⟩
  have ball : Metric.closedBall x r ⊆ U := (Metric.closedBall_subset_cthickening hx r).trans hrU
  have mem : ∀ t ∈ Icc (0:ℝ) 1, x + t • v ∈ Metric.closedBall x r := fun t ht => by
    rw [mem_closedBall_iff_norm, add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht.1]
    exact (mul_le_of_le_one_left (norm_nonneg _) ht.2).trans hv
  refine ⟨by simpa using ball (mem 1 (by simp)), ?_⟩
  have lip : ∀ t ∈ Icc (0:ℝ) 1, ‖g (x + t • v) - g x‖ ≤ (|L| + 1) * (t * ‖v‖) := fun t ht => by
    have := (convex_closedBall x r).norm_image_sub_le_of_norm_fderiv_le (𝕜 := ℝ) (f := g) (C := |L| + 1)
      (fun y hy => (h.smooth.differentiableOn (by norm_num)).differentiableAt (h.isOpen.mem_nhds (ball hy)))
      (fun y hy => (hL y (Metric.closedBall_subset_cthickening hx r hy)).trans ((le_abs_self L).trans (by linarith))) (Metric.mem_closedBall_self hr.le) (mem t ht)
    rwa [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht.1] at this
  have d : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt (fun t : ℝ => f (x + t • v)) (inner ℝ (g (x + t • v)) v) t := fun t ht => line_deriv (h.grad _ (ball (mem t ht)))
  have d2 : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt (fun t : ℝ => f (x + t • v) - (t * inner ℝ (g x) v - (|L| + 1) / 2 * ‖v‖ ^ 2 * t ^ 2)) (inner ℝ (g (x + t • v)) v - (1 * inner ℝ (g x) v - (|L| + 1) / 2 * ‖v‖ ^ 2 * (2 * t))) t := fun t ht =>
    (d t ht).sub (((hasDerivAt_id t).mul_const _).sub ((by simpa using hasDerivAt_pow 2 t : HasDerivAt (fun t : ℝ => t ^ 2) (2 * t) t).const_mul _))
  have mono := monotoneOn_of_deriv_nonneg (convex_Icc (0:ℝ) 1) (fun t ht => (d2 t ht).continuousAt.continuousWithinAt) (fun t ht => (d2 t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
    have ht := interior_subset ht
    rw [(d2 t ht).deriv]
    have h1 : |inner ℝ (g (x + t • v) - g x) v| ≤ (|L| + 1) * (t * ‖v‖) * ‖v‖ := (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (lip t ht) (norm_nonneg _))
    rw [inner_sub_left] at h1
    have := (abs_le.1 h1).1
    nlinarith
  have := mono (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
  simp only [zero_smul, add_zero, one_smul] at this
  linarith

/-- What a nearest point gains, and how far off it is. -/
lemma step_parts (h : Climbs D U f g x₀) {x y : E} (hx : x ∈ D) {s : ℝ} (hs : 0 < s) (hy : IsNearest D (x + s • g x) y) : ‖y - x‖ ^ 2 ≤ s * inner ℝ (g x) (y - x) ∧ ‖y - x‖ ≤ s * ‖g x‖ := by
  have h1 := nearest_side h.convex hy hx
  have h2 : inner ℝ (x + s • g x - y) (x - y) = ‖y - x‖ ^ 2 - s * inner ℝ (g x) (y - x) := by
    rw [show x + s • g x - y = s • g x - (y - x) by abel, show x - y = -(y - x) by abel, inner_neg_right, inner_sub_left, inner_smul_left, real_inner_self_eq_norm_sq]; simp only [conj_trivial]; ring
  rw [h2] at h1
  have h3 : ‖y - x‖ ^ 2 ≤ s * inner ℝ (g x) (y - x) := by linarith
  refine ⟨h3, ?_⟩
  have h4 : s * inner ℝ (g x) (y - x) ≤ s * (‖g x‖ * ‖y - x‖) := mul_le_mul_of_nonneg_left (real_inner_le_norm _ _) hs.le
  rcases (norm_nonneg (y - x)).eq_or_lt with h5 | h5
  · rw [← h5]; positivity
  · nlinarith

/-- One number `s⋆ > 0` such that every step with `s ≤ s⋆` is enough, from every good point. -/
lemma short_enough (h : Climbs D U f g x₀) : ∃ S > 0, ∀ x ∈ Good D U f x₀, ∀ s, 0 < s → s ≤ S → ∀ y, IsNearest D (x + s • g x) y → Enough U f x s y := by
  obtain ⟨r, hr, L, hL, G, hG, key⟩ := parabola h
  refine ⟨min (1 / L) (r / G), lt_min (by positivity) (by positivity), fun x hx s hs hsS y hy => ?_⟩
  obtain ⟨h1, h2⟩ := key x hx
  obtain ⟨h3, h4⟩ := step_parts h hx.1 hs hy
  have h5 : s * L ≤ 1 := by have := hsS.trans (min_le_left _ _); rwa [le_div_iff₀ hL] at this
  have h6 : ‖y - x‖ ≤ r := by
    have := hsS.trans (min_le_right _ _); rw [le_div_iff₀ hG] at this
    exact h4.trans ((mul_le_mul_of_nonneg_left h1 hs.le).trans this)
  obtain ⟨h7, h8⟩ := h2 _ h6
  rw [add_sub_cancel] at h7 h8
  refine ⟨h7, le_trans ?_ h8⟩
  have h9 : ‖y - x‖ ^ 2 / s ≤ inner ℝ (g x) (y - x) := by rw [div_le_iff₀ hs]; linarith
  have h10 : L / 2 * ‖y - x‖ ^ 2 ≤ ‖y - x‖ ^ 2 / (2 * s) := by rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg ‖y - x‖]
  have h11 : ‖y - x‖ ^ 2 / (4 * s) = ‖y - x‖ ^ 2 / s * (1 / 4) := by field_simp
  have h12 : ‖y - x‖ ^ 2 / (2 * s) = ‖y - x‖ ^ 2 / s * (1 / 2) := by field_simp
  have h13 : 0 ≤ ‖y - x‖ ^ 2 / s := by positivity
  rw [h11]; rw [h12] at h10; linarith

/-- **Lemma B** of semiparametric.rst: from every good point the halving ends, so there is a step. -/
theorem lemmaB_step (h : Climbs D U f g x₀) {x : E} (hx : x ∈ Good D U f x₀) : ∃ y, Step D U f g x y := by
  classical
  obtain ⟨S, hS, key⟩ := short_enough h
  have near := fun s : ℝ => nearest_exists h.closed ⟨x₀, h.start.1⟩ (x + s • g x)
  have ex : ∃ j : ℕ, ∃ y, IsNearest D (x + (1 / 2 : ℝ) ^ j • g x) y ∧ Enough U f x ((1 / 2) ^ j) y := by
    obtain ⟨j, hj⟩ := exists_pow_lt_of_lt_one hS (by norm_num : (1/2 : ℝ) < 1)
    obtain ⟨y, hy⟩ := near ((1 / 2) ^ j)
    exact ⟨j, y, hy, key x hx _ (by positivity) hj.le y hy⟩
  obtain ⟨y, h1, h2⟩ := Nat.find_spec ex
  exact ⟨y, Nat.find ex, h1, h2, fun i hi y' h3 h4 => Nat.find_min ex hi ⟨y', h3, h4⟩⟩

omit [FiniteDimensional ℝ E] in
lemma step_good {x y : E} (hx : x ∈ Good D U f x₀) (h : Step D U f g x y) : y ∈ Good D U f x₀ ∧ ‖y - x‖ ^ 2 ≤ 4 * (f y - f x) := by
  obtain ⟨j, h1, h2, -⟩ := h
  have p : (0:ℝ) < (1 / 2) ^ j := by positivity
  have q : ((1:ℝ) / 2) ^ j ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have h3 : ‖y - x‖ ^ 2 / 4 ≤ ‖y - x‖ ^ 2 / (4 * (1 / 2) ^ j) := div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (by linarith)
  have h4 := h2.2
  exact ⟨⟨h1.1, h2.1, by have := hx.2.2; nlinarith [sq_nonneg ‖y - x‖]⟩, by linarith⟩

/-- `b` is a highest point. -/
def IsBest (D U : Set E) (f : E → ℝ) (b : E) : Prop := b ∈ D ∧ b ∈ U ∧ ∀ z ∈ D, z ∈ U → f z ≤ f b

/-- Where the climb gathers is a highest point. -/
lemma gathers (h : Climbs D U f g x₀) {x : ℕ → E} (h0 : x 0 = x₀) (hx : ∀ k, Step D U f g (x k) (x (k + 1))) {φ : ℕ → ℕ} (hφ : StrictMono φ) {a : E} (ha : Tendsto (x ∘ φ) atTop (𝓝 a)) :
    IsBest D U f a ∧ Tendsto (fun k => f (x k)) atTop (𝓝 (f a)) := by
  have good : ∀ k, x k ∈ Good D U f x₀ := fun k => by
    induction k with
    | zero => rw [h0]; exact ⟨h.start.1, h.start.2, le_rfl⟩
    | succ k ih => exact (step_good ih (hx k)).1
  have haG : a ∈ Good D U f x₀ := h.compact.isClosed.mem_of_tendsto ha (.of_forall fun k => good _)
  have fc : ContinuousAt f a := (h.grad a haG.2.1).continuousAt
  have mono : Monotone fun k => f (x k) := monotone_nat_of_le_succ fun k => by have := (step_good (good k) (hx k)).2; nlinarith [sq_nonneg ‖x (k + 1) - x k‖]
  have lim : Tendsto (fun k => f (x k)) atTop (𝓝 (f a)) := (tendsto_iff_tendsto_subseq_of_monotone mono hφ.tendsto_atTop).2 (fc.tendsto.comp ha)
  have small : Tendsto (fun k => x (k + 1) - x k) atTop (𝓝 0) := by
    have h1 : Tendsto (fun k => 4 * (f (x (k + 1)) - f (x k))) atTop (𝓝 0) := by
      have := ((lim.comp (tendsto_add_atTop_nat 1)).sub lim).const_mul 4
      simpa using this
    have h2 : Tendsto (fun k => ‖x (k + 1) - x k‖ ^ 2) atTop (𝓝 0) := squeeze_zero (fun k => sq_nonneg _) (fun k => (step_good (good k) (hx k)).2) h1
    have h3 := (Real.continuous_sqrt.tendsto 0).comp h2
    rw [Real.sqrt_zero] at h3
    exact tendsto_zero_iff_norm_tendsto_zero.2 (h3.congr fun k => Real.sqrt_sq (norm_nonneg _))
  have next : Tendsto (fun k => x (φ k + 1)) atTop (𝓝 a) := by
    have := ha.add (small.comp hφ.tendsto_atTop)
    rw [add_zero] at this
    exact this.congr fun k => by simp
  -- the step lengths stay above one number
  obtain ⟨S, hS, key⟩ := short_enough h
  choose j hj1 hj2 hj3 using hx
  have long : ∀ k, min 1 (S / 2) ≤ (1 / 2 : ℝ) ^ j k := fun k => by
    rcases Nat.eq_zero_or_pos (j k) with h1 | h1
    · rw [h1, pow_zero]; exact min_le_left _ _
    · obtain ⟨i, hi⟩ : ∃ i, j k = i + 1 := ⟨j k - 1, by omega⟩
      obtain ⟨y, hy⟩ := nearest_exists h.closed ⟨x₀, h.start.1⟩ (x k + (1 / 2 : ℝ) ^ i • g (x k))
      have h2 := hj3 k i (by omega) y hy
      have h3 : S < (1 / 2 : ℝ) ^ i := by
        by_contra hc
        exact h2 (key _ (good k) _ (by positivity) (not_lt.1 hc) y hy)
      rw [hi, pow_succ]
      exact (min_le_right _ _).trans (by linarith)
  have gc : Tendsto (fun k => g (x (φ k))) atTop (𝓝 (g a)) := ((h.smooth.continuousOn.continuousAt (h.isOpen.mem_nhds haG.2.1)).tendsto).comp ha
  have flat : ∀ z ∈ D, inner ℝ (g a) (z - a) ≤ 0 := fun z hz => by
    have h1 : ∀ k, inner ℝ (g (x (φ k))) (z - x (φ k + 1)) ≤ ‖x (φ k + 1) - x (φ k)‖ * ‖z - x (φ k + 1)‖ / min 1 (S / 2) := fun k => by
      have a1 := nearest_side h.convex (hj1 (φ k)) hz
      have p : (0:ℝ) < (1 / 2) ^ j (φ k) := by positivity
      rw [show x (φ k) + (1 / 2 : ℝ) ^ j (φ k) • g (x (φ k)) - x (φ k + 1) = (1 / 2 : ℝ) ^ j (φ k) • g (x (φ k)) - (x (φ k + 1) - x (φ k)) by abel, inner_sub_left, inner_smul_left] at a1
      have a2 := real_inner_le_norm (x (φ k + 1) - x (φ k)) (z - x (φ k + 1))
      simp only [conj_trivial] at a1
      have a3 : (0:ℝ) < min 1 (S / 2) := lt_min one_pos (by positivity)
      rw [le_div_iff₀ a3]
      rcases le_or_gt (inner ℝ (g (x (φ k))) (z - x (φ k + 1))) 0 with h4 | h4
      · exact (mul_nonpos_of_nonpos_of_nonneg h4 a3.le).trans (by positivity)
      · nlinarith [long (φ k)]
    have h2 : Tendsto (fun k => inner ℝ (g (x (φ k))) (z - x (φ k + 1))) atTop (𝓝 (inner ℝ (g a) (z - a))) := gc.inner (next.const_sub z)
    have h3 : Tendsto (fun k => ‖x (φ k + 1) - x (φ k)‖ * ‖z - x (φ k + 1)‖ / min 1 (S / 2)) atTop (𝓝 (0 * ‖z - a‖ / min 1 (S / 2))) := by
      refine (Tendsto.mul ?_ (next.const_sub z).norm).div_const _
      simpa using (small.comp hφ.tendsto_atTop).norm
    rw [zero_mul, zero_div] at h3
    exact le_of_tendsto_of_tendsto' h2 h3 h1
  refine ⟨⟨haG.1, haG.2.1, fun z hz hzU => ?_⟩, lim⟩
  linarith [below_tangent h.concave ⟨haG.1, haG.2.1⟩ ⟨hz, hzU⟩ (h.grad a haG.2.1), flat z hz]

/-- **Lemma B** of semiparametric.rst: the values of the climb tend to the highest one. -/
theorem lemmaB_values (h : Climbs D U f g x₀) {x : ℕ → E} (h0 : x 0 = x₀) (hx : ∀ k, Step D U f g (x k) (x (k + 1))) : ∃ b, IsBest D U f b ∧ Tendsto (fun k => f (x k)) atTop (𝓝 (f b)) := by
  have good : ∀ k, x k ∈ Good D U f x₀ := fun k => by
    induction k with
    | zero => rw [h0]; exact ⟨h.start.1, h.start.2, le_rfl⟩
    | succ k ih => exact (step_good ih (hx k)).1
  obtain ⟨a, -, φ, hφ, ha⟩ := h.compact.tendsto_subseq good
  exact ⟨a, gathers h h0 hx hφ ha⟩

/-- **Lemma B** of semiparametric.rst: where there is one highest point only, the climb tends to it. -/
theorem lemmaB_arrives (h : Climbs D U f g x₀) {x : ℕ → E} (h0 : x 0 = x₀) (hx : ∀ k, Step D U f g (x k) (x (k + 1))) {b : E} (one : ∀ c, IsBest D U f c → c = b) : Tendsto x atTop (𝓝 b) := by
  have good : ∀ k, x k ∈ Good D U f x₀ := fun k => by
    induction k with
    | zero => rw [h0]; exact ⟨h.start.1, h.start.2, le_rfl⟩
    | succ k ih => exact (step_good ih (hx k)).1
  refine tendsto_of_subseq_tendsto fun ψ hψ => ?_
  obtain ⟨a, -, φ, hφ, ha⟩ := h.compact.tendsto_subseq fun k => good (ψ k)
  obtain ⟨χ, hχ, hm⟩ := strictMono_subseq_of_tendsto_atTop (hψ.comp hφ.tendsto_atTop)
  have h1 := (gathers h h0 hx hm (a := a) (ha.comp hχ.tendsto_atTop)).1
  exact ⟨φ, by rw [← one a h1]; exact ha⟩

#print axioms lemmaB_step
#print axioms lemmaB_values
#print axioms lemmaB_arrives

end Surpyval.SemiparametricClimb
