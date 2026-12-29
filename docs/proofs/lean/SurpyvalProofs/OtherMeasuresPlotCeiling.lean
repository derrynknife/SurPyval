import SurpyvalProofs.OtherMeasuresPlotScale
import SurpyvalProofs.Plotting

/-!
# How high the correlation of a plot can be over a stretch of offsets

Theorem 3 of other_measures.rst, with what the page has after it: the last piece, up to the first plotted age, and how it is shown that no offset is best. `s = 1 / (m - gamma)`.
The angle between two lists of numbers is that of the lists about their means: `arccos` of their correlation.
-/

open Finset Real Filter Topology
open Surpyval Surpyval.OtherMeasuresPlotScale

namespace Surpyval.OtherMeasuresPlotCeiling

variable {ι : Type*} (S : Finset ι)

/-- A list of numbers about its mean, as a vector. -/
noncomputable def dev (f : ι → ℝ) : EuclideanSpace ℝ S := WithLp.toLp 2 fun i => f i - avg S f

/-- The plain length: no mean is taken away. -/
noncomputable def size (f : ι → ℝ) : ℝ := √(∑ i ∈ S, f i ^ 2)

/-- The length about the mean. -/
noncomputable def spread (f : ι → ℝ) : ℝ := √(cov S f f)

variable {S}

lemma inner_dev (f g : ι → ℝ) : inner ℝ (dev S f) (dev S g) = cov S f g := by
  rw [PiLp.inner_apply, cov, ← sum_coe_sort S fun i => (f i - avg S f) * (g i - avg S g)]
  exact sum_congr rfl fun i _ => by simp [dev, mul_comm]

lemma norm_dev (f : ι → ℝ) : ‖dev S f‖ = spread S f := by
  rw [spread, ← inner_dev, real_inner_self_eq_norm_sq, sqrt_sq (norm_nonneg _)]

lemma avg_add (f g : ι → ℝ) : avg S (fun i => f i + g i) = avg S f + avg S g := by
  unfold avg; rw [sum_add_distrib, add_div]

lemma avg_mul (k : ℝ) (f : ι → ℝ) : avg S (fun i => k * f i) = k * avg S f := by
  unfold avg; rw [← mul_sum, mul_div_assoc]

lemma dev_add (f g : ι → ℝ) : dev S (fun i => f i + g i) = dev S f + dev S g := by
  ext i; simp only [dev, avg_add, PiLp.add_apply]; ring

lemma dev_sub (f g : ι → ℝ) : dev S (fun i => f i - g i) = dev S f - dev S g := by
  have e : (fun i => f i - g i) = fun i => f i + -1 * g i := by funext i; ring
  ext i; rw [e]; simp only [dev, avg_add, avg_mul, PiLp.sub_apply]; ring

/-- Taking the mean away does not make it longer. -/
lemma spread_le (f : ι → ℝ) : spread S f ≤ size S f := by
  refine sqrt_le_sqrt ?_
  rcases S.eq_empty_or_nonempty with rfl | hS
  · simp [cov]
  · rw [cov_right hS]
    have e : ∑ i ∈ S, (f i - avg S f) * f i = ∑ i ∈ S, f i ^ 2 - avg S f * ∑ i ∈ S, f i := by
      rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
    rw [e, sum_avg hS f]
    have : 0 ≤ (#S : ℝ) * avg S f ^ 2 := by positivity
    nlinarith

lemma size_mono {f g : ι → ℝ} (h : ∀ i ∈ S, |f i| ≤ |g i|) : size S f ≤ size S g :=
  sqrt_le_sqrt (sum_le_sum fun i hi => sq_le_sq.2 (h i hi))

/-- The angle between two lists, about their means. -/
noncomputable def turn (S : Finset ι) (f g : ι → ℝ) : ℝ := arccos (corr S f g)

lemma turn_eq (f g : ι → ℝ) : turn S f g = InnerProductGeometry.angle (dev S f) (dev S g) := by
  rw [turn, InnerProductGeometry.angle, inner_dev, norm_dev, norm_dev]; rfl

lemma cos_turn (f g : ι → ℝ) : cos (turn S f g) = corr S f g := by
  rw [turn_eq, InnerProductGeometry.cos_angle, inner_dev, norm_dev, norm_dev]; rfl

/-- A vector that is moved by less than its length turns by at most this much. -/
lemma angle_moved {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {a b : E} {q l : ℝ} (hq : ‖b - a‖ ≤ q) (hl : l ≤ ‖a‖) (hql : q < l) :
    InnerProductGeometry.angle b a ≤ arcsin (q / l) := by
  have q0 : 0 ≤ q := (norm_nonneg _).trans hq
  have l0 : 0 < l := q0.trans_lt hql
  have a0 : 0 < ‖a‖ := l0.trans_le hl
  have b0 : 0 < ‖b‖ := by
    have := norm_sub_norm_le a b
    rw [norm_sub_rev] at this; linarith
  have r1 : q / l ≤ 1 := (div_le_one l0).2 hql.le
  have r0 : 0 ≤ q / l := by positivity
  have hs : 0 ≤ arcsin (q / l) := arcsin_nonneg.2 r0
  refine (strictAntiOn_cos.le_iff_ge ⟨hs, (arcsin_le_pi_div_two _).trans (by linarith [pi_pos])⟩
    ⟨InnerProductGeometry.angle_nonneg _ _, InnerProductGeometry.angle_le_pi _ _⟩).1 ?_
  rw [cos_arcsin, InnerProductGeometry.cos_angle, le_div_iff₀ (by positivity)]
  have e := norm_sub_sq_real b a
  have q2 : ‖b - a‖ ^ 2 ≤ q ^ 2 := by gcongr
  set w := √(1 - (q / l) ^ 2) with hw
  have w0 : 0 ≤ w := sqrt_nonneg _
  have w2 : w ^ 2 = 1 - (q / l) ^ 2 := sq_sqrt (by nlinarith)
  have q3 : q ^ 2 ≤ (q / l) ^ 2 * ‖a‖ ^ 2 := by
    rw [div_pow, div_mul_eq_mul_div, le_div_iff₀ (by positivity)]; gcongr
  nlinarith [sq_nonneg (‖b‖ - w * ‖a‖)]

/-- **From a vector that is near a line to the correlation**: the last lines of the proof. -/
lemma ceiling {u v R Y : ι → ℝ} {th l : ℝ} (hu : ∀ i ∈ S, |u i - v i| ≤ |R i|) (hl : l ≤ spread S v) (hR : size S R < l) (hth : th ≤ turn S v Y) :
    corr S u Y ≤ cos (max 0 (th - arcsin (size S R / l))) := by
  have near : ‖dev S u - dev S v‖ ≤ size S R := by
    rw [← dev_sub, norm_dev]
    exact (spread_le _).trans (size_mono hu)
  have h1 := angle_moved near (by rw [norm_dev]; exact hl) hR
  have h2 := InnerProductGeometry.angle_le_angle_add_angle (dev S v) (dev S u) (dev S Y)
  rw [InnerProductGeometry.angle_comm (dev S v) (dev S u)] at h2
  rw [turn_eq] at hth
  rw [← cos_turn, turn_eq]
  have a0 := InnerProductGeometry.angle_nonneg (dev S u) (dev S Y)
  refine cos_le_cos_of_nonneg_of_le_pi (le_max_left _ _) (InnerProductGeometry.angle_le_pi _ _) (max_le a0 ?_)
  linarith

/-! ## The plot -/

variable {x Y : ι → ℝ}

/-- The plot's ages on the scale of the offset `m - 1 / s`. -/
noncomputable def onScale (x : ι → ℝ) (m s : ℝ) (i : ι) : ℝ := y s (x i - m)

/-- **What the correlation is of**: for `s > 0` that of the plot with the offset `m - 1 / s`, and for `s = 0` that of the ages themselves. -/
lemma corr_onScale (hS : S.Nonempty) {m s : ℝ} (hs : 0 ≤ s) (hx : ∀ i ∈ S, 0 < 1 + s * (x i - m)) :
    corr S (onScale x m s) Y = if s = 0 then corr S x Y else offsetCorr S x Y (m - 1 / s) := by
  split_ifs with h0
  · have : (fun i => -m + 1 * x i) = onScale x m s := by funext i; simp [onScale, y, h0]; ring
    rw [← this]; exact corr_shift hS one_pos _ _ _
  · have hs : 0 < s := lt_of_le_of_ne hs (Ne.symm h0)
    rw [offsetCorr, ← corr_shift hS hs (log (1 / s)) (onScale x m s)]
    refine corr_congr fun i hi => ?_
    have h1 := hx i hi
    have e : x i - (m - 1 / s) = 1 / s * (1 + s * (x i - m)) := by field_simp; ring
    rw [e, log_mul (by positivity) h1.ne', onScale, y, ite_eq_right h0]; field_simp

/-- The half way between: `R` of the page. -/
noncomputable def halfWay (x : ι → ℝ) (m s0 s1 : ℝ) (i : ι) : ℝ := (s1 - s0) / 4 * (y1 s1 (x i - m) - y1 s0 (x i - m))

/-- **Theorem 3** of other_measures.rst. On a piece `[s0, s1]` let `th` be at most the angle between `Y` and `A + k B` for every `k` between 0 and 1, and `l` at most the length of `A + k B`,
with `A = u(s0)` and `B = u(s1) - u(s0)`, all about their means. If the plain length of `R` is below `l`, no correlation on the piece is above `cos max(0, th - arcsin(|R| / l))`. -/
theorem plot_piece_ceiling {m s0 s1 th l : ℝ} (h01 : s0 ≤ s1) (h0 : ∀ i ∈ S, 0 < 1 + s0 * (x i - m)) (h1 : ∀ i ∈ S, 0 < 1 + s1 * (x i - m))
    (hth : ∀ k ∈ Set.Icc (0 : ℝ) 1, th ≤ turn S (fun i => onScale x m s0 i + k * (onScale x m s1 i - onScale x m s0 i)) Y)
    (hl : ∀ k ∈ Set.Icc (0 : ℝ) 1, l ≤ spread S (fun i => onScale x m s0 i + k * (onScale x m s1 i - onScale x m s0 i)))
    (hR : size S (halfWay x m s0 s1) < l) {s : ℝ} (hs : s ∈ Set.Icc s0 s1) :
    corr S (onScale x m s) Y ≤ cos (max 0 (th - arcsin (size S (halfWay x m s0 s1) / l))) := by
  obtain ⟨k, hk, hsk⟩ : ∃ k ∈ Set.Icc (0 : ℝ) 1, s = s0 + k * (s1 - s0) := by
    rcases h01.eq_or_lt with rfl | hlt
    · exact ⟨0, by norm_num, by linarith [hs.1, hs.2]⟩
    · have hT := sub_pos.2 hlt
      exact ⟨(s - s0) / (s1 - s0), ⟨div_nonneg (by linarith [hs.1]) hT.le, (div_le_one hT).2 (by linarith [hs.2])⟩, by field_simp; ring⟩
  refine ceiling (v := fun i => onScale x m s0 i + k * (onScale x m s1 i - onScale x m s0 i)) (fun i hi => ?_) (hl k hk) hR (hth k hk)
  rw [hsk]
  exact chord (h0 i hi) (h1 i hi) h01 hk.1 hk.2

/-- **The last piece** (after Theorem 3), up to the first plotted age `x1 = m - 1 / s1`, which has no chord. The ages after it move by at most `|u(s1) - u(s0)|`, and the first by any
length downwards. -/
theorem plot_last_piece {m s0 s1 th l x1 : ℝ} (h01 : s0 ≤ s1) (h0 : ∀ i ∈ S, 0 < 1 + s0 * (x i - m)) (h1 : ∀ i ∈ S, x i ≠ x1 → 0 < 1 + s1 * (x i - m))
    (hth : ∀ k, 0 ≤ k → th ≤ turn S (fun i => onScale x m s0 i - k * if x i = x1 then 1 else 0) Y)
    (hl : ∀ k, 0 ≤ k → l ≤ spread S (fun i => onScale x m s0 i - k * if x i = x1 then 1 else 0))
    (hR : size S (fun i => if x i = x1 then 0 else onScale x m s1 i - onScale x m s0 i) < l)
    {s : ℝ} (hs0 : s0 ≤ s) (hs1 : s < s1) (hs : ∀ i ∈ S, 0 < 1 + s * (x i - m)) :
    corr S (onScale x m s) Y ≤ cos (max 0 (th - arcsin (size S (fun i => if x i = x1 then 0 else onScale x m s1 i - onScale x m s0 i) / l))) := by
  classical
  by_cases hf : ∃ j ∈ S, x j = x1
  · obtain ⟨j, hj, hjx⟩ := hf
    have hk : 0 ≤ onScale x m s0 j - onScale x m s j := sub_nonneg.2 (y_falls (h0 j hj) (hs j hj) hs0)
    refine ceiling (v := fun i => onScale x m s0 i - (onScale x m s0 j - onScale x m s j) * if x i = x1 then 1 else 0) (fun i hi => ?_) (hl _ hk) hR (hth _ hk)
    by_cases hi1 : x i = x1
    · simp only [hi1, ite_true]
      have : ∀ t, onScale x m t i = onScale x m t j := fun t => by unfold onScale; rw [hi1, hjx]
      rw [this, this]; simp
    · simp only [hi1, ite_false, mul_zero, sub_zero]
      have a := y_falls (h0 i hi) (hs i hi) hs0
      have b := y_falls (hs i hi) (h1 i hi hi1) hs1.le
      unfold onScale
      rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith
  · push Not at hf
    refine ceiling (v := fun i => onScale x m s0 i - 0 * if x i = x1 then 1 else 0) (fun i hi => ?_) (hl 0 le_rfl) hR (hth 0 le_rfl)
    have hi1 := hf i hi
    simp only [hi1, ite_false, mul_zero, sub_zero]
    have a := y_falls (h0 i hi) (hs i hi) hs0
    have b := y_falls (hs i hi) (h1 i hi hi1) hs1.le
    unfold onScale
    rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith

/-! ## That no offset is best -/

/-- The slopes of the plot's ages on the scale. -/
noncomputable def slopes (x : ι → ℝ) (m s : ℝ) (i : ι) : ℝ := y1 s (x i - m)

/-- The sign of the slope of the correlation: `N` of the page, for a `Y` of any length. -/
noncomputable def N (S : Finset ι) (u w Y : ι → ℝ) : ℝ := cov S w Y * cov S u u - cov S u Y * cov S u w

lemma hasDerivAt_avg {F : ℝ → ι → ℝ} {F' : ι → ℝ} {s : ℝ} (h : ∀ i ∈ S, HasDerivAt (fun s => F s i) (F' i) s) :
    HasDerivAt (fun s => avg S (F s)) (avg S F') s := (HasDerivAt.fun_sum h).div_const _

lemma hasDerivAt_cov {F G : ℝ → ι → ℝ} {F' G' : ι → ℝ} {s : ℝ} (h : ∀ i ∈ S, HasDerivAt (fun s => F s i) (F' i) s)
    (hG : ∀ i ∈ S, HasDerivAt (fun s => G s i) (G' i) s) : HasDerivAt (fun s => cov S (F s) (G s)) (cov S F' (G s) + cov S (F s) G') s := by
  have := HasDerivAt.fun_sum fun i hi => ((h i hi).sub (hasDerivAt_avg h)).mul ((hG i hi).sub (hasDerivAt_avg hG))
  refine this.congr_deriv ?_
  unfold cov; rw [← sum_add_distrib]; rfl

/-- **The slope of the correlation** in `s`. -/
lemma hasDerivAt_corr {m s : ℝ} (h : ∀ i ∈ S, 0 < 1 + s * (x i - m)) (hu : 0 < cov S (onScale x m s) (onScale x m s)) (hY : 0 < cov S Y Y) :
    HasDerivAt (fun s => corr S (onScale x m s) Y)
      (N S (onScale x m s) (slopes x m s) Y / (√(cov S (onScale x m s) (onScale x m s)) ^ 3 * √(cov S Y Y))) s := by
  have d : ∀ i ∈ S, HasDerivAt (fun s => onScale x m s i) (slopes x m s i) s := fun i hi => hasDerivAt_y (h i hi)
  have c1 := hasDerivAt_cov (G := fun _ => Y) (G' := fun _ => 0) d fun i _ => hasDerivAt_const s (Y i)
  have c2 := (hasDerivAt_cov d d).sqrt hu.ne'
  have p1 := sqrt_pos.2 hu
  have p2 := sqrt_pos.2 hY
  refine (c1.div (c2.mul_const _) (by positivity)).congr_deriv ?_
  have z : cov S (onScale x m s) (fun _ : ι => (0 : ℝ)) = 0 := by unfold cov avg; simp
  rw [z, cov_comm (slopes x m s) (onScale x m s), N]
  set a := √(cov S (onScale x m s) (onScale x m s)) with ha
  have a2 : cov S (onScale x m s) (onScale x m s) = a ^ 2 := (sq_sqrt hu.le).symm
  rw [a2]; field_simp; ring

/-- How far `N` can move: the page's `2 d2 U² + 4 d1 U V`, for a `Y` of the length `L`. -/
lemma N_moves {u0 w0 u w : ι → ℝ} {d1 d2 U V L : ℝ} (hu : spread S (fun i => u i - u0 i) ≤ d1) (hw : spread S (fun i => w i - w0 i) ≤ d2)
    (hU : spread S u0 + d1 ≤ U) (hV : spread S w0 + d2 ≤ V) (hL : spread S Y = L) : N S u w Y ≤ N S u0 w0 Y + (2 * d2 * U ^ 2 + 4 * d1 * U * V) * L := by
  set a := dev S u - dev S u0 with ha
  set b := dev S w - dev S w0 with hb
  have na : ‖a‖ ≤ d1 := by rw [ha, ← dev_sub, norm_dev]; exact hu
  have nb : ‖b‖ ≤ d2 := by rw [hb, ← dev_sub, norm_dev]; exact hw
  have d10 := (norm_nonneg _).trans na
  have d20 := (norm_nonneg _).trans nb
  have n0 : ‖dev S u0‖ ≤ U := by rw [norm_dev]; linarith
  have m0 : ‖dev S w0‖ ≤ V := by rw [norm_dev]; linarith
  have U0 := (norm_nonneg _).trans n0
  have V0 := (norm_nonneg _).trans m0
  have eu : dev S u = dev S u0 + a := by rw [ha]; abel
  have ew : dev S w = dev S w0 + b := by rw [hb]; abel
  have n1 : ‖dev S u‖ ≤ U := by rw [eu]; refine (norm_add_le _ _).trans ?_; rw [norm_dev]; linarith
  have m1 : ‖dev S w‖ ≤ V := by rw [ew]; refine (norm_add_le _ _).trans ?_; rw [norm_dev]; linarith
  have nY : ‖dev S Y‖ = L := by rw [norm_dev]; exact hL
  have L0 : 0 ≤ L := nY ▸ norm_nonneg _
  have cs : ∀ (p q : EuclideanSpace ℝ S) (c e : ℝ), ‖p‖ ≤ c → ‖q‖ ≤ e → |inner ℝ p q| ≤ c * e := fun p q c e hp hq =>
    (abs_real_inner_le_norm p q).trans (mul_le_mul hp hq (norm_nonneg _) ((norm_nonneg _).trans hp))
  have two : ∀ {p q c e : ℝ}, |p| ≤ c → |q| ≤ e → p * q ≤ c * e := fun {p q c e} hp hq =>
    (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul hp hq (abs_nonneg _) ((abs_nonneg _).trans hp))
  have two' : ∀ {p q c e : ℝ}, |p| ≤ c → |q| ≤ e → -(p * q) ≤ c * e := fun {p q c e} hp hq =>
    (neg_le_abs _).trans (by rw [abs_mul]; exact mul_le_mul hp hq (abs_nonneg _) ((abs_nonneg _).trans hp))
  -- in terms of the vectors
  unfold N
  simp only [← inner_dev]
  set Q := dev S Y
  have e1 : inner ℝ (dev S w) Q * inner ℝ (dev S u) (dev S u) - inner ℝ (dev S u) Q * inner ℝ (dev S u) (dev S w) =
      (inner ℝ (dev S w0) Q * inner ℝ (dev S u0) (dev S u0) - inner ℝ (dev S u0) Q * inner ℝ (dev S u0) (dev S w0)) +
      (inner ℝ b Q * inner ℝ (dev S u) (dev S u) + inner ℝ (dev S w0) Q * inner ℝ a (dev S u) + inner ℝ (dev S w0) Q * inner ℝ (dev S u0) a) +
      (-(inner ℝ a Q * inner ℝ (dev S u) (dev S w)) + -(inner ℝ (dev S u0) Q * inner ℝ a (dev S w)) + -(inner ℝ (dev S u0) Q * inner ℝ (dev S u0) b)) := by
    rw [eu, ew]; simp only [inner_add_left, inner_add_right, real_inner_comm]; ring
  rw [e1]
  have t1 := two (cs b Q _ _ nb nY.le) (cs _ _ _ _ n1 n1)
  have t2 := two (cs _ Q _ _ m0 nY.le) (cs a _ _ _ na n1)
  have t3 := two (cs _ Q _ _ m0 nY.le) (cs _ a _ _ n0 na)
  have t4 := two' (cs a Q _ _ na nY.le) (cs _ _ _ _ n1 m1)
  have t5 := two' (cs _ Q _ _ n0 nY.le) (cs a _ _ _ na m1)
  have t6 := two' (cs _ Q _ _ n0 nY.le) (cs _ b _ _ n0 nb)
  nlinarith

/-- **That there is none** (after Theorem 3), on a first piece `[0, s1]`: if `N(0)` with the most that it can move by is below 0, the correlation falls all over the piece, and each
offset of it has a lower one than the ages themselves. -/
theorem plot_first_piece_falls {m s1 d1 d2 U V : ℝ} (h1 : ∀ i ∈ S, 0 < 1 + s1 * (x i - m)) (hY : 0 < cov S Y Y)
    (hu : ∀ s ∈ Set.Icc 0 s1, 0 < cov S (onScale x m s) (onScale x m s))
    (hd1 : size S (fun i => onScale x m s1 i - onScale x m 0 i) ≤ d1) (hd2 : size S (fun i => slopes x m s1 i - slopes x m 0 i) ≤ d2)
    (hU : spread S (onScale x m 0) + d1 ≤ U) (hV : spread S (slopes x m 0) + d2 ≤ V)
    (hN : N S (onScale x m 0) (slopes x m 0) Y / √(cov S Y Y) + 2 * d2 * U ^ 2 + 4 * d1 * U * V < 0) :
    StrictAntiOn (fun s => corr S (onScale x m s) Y) (Set.Icc 0 s1) := by
  have inside : ∀ s ∈ Set.Icc 0 s1, ∀ i ∈ S, 0 < 1 + s * (x i - m) := fun s hs i hi => by
    rcases le_total 0 (x i - m) with h | h
    · have := mul_nonneg hs.1 h; linarith
    · nlinarith [h1 i hi, hs.2]
  have hd : ∀ s ∈ Set.Icc 0 s1, HasDerivAt (fun s => corr S (onScale x m s) Y) _ s := fun s hs => hasDerivAt_corr (inside s hs) (hu s hs) hY
  refine strictAntiOn_of_deriv_neg (convex_Icc 0 s1) (fun s hs => (hd s hs).continuousAt.continuousWithinAt) fun s hs => ?_
  have hs := interior_subset hs
  rw [(hd s hs).deriv]
  have p1 := sqrt_pos.2 (hu s hs)
  have p2 := sqrt_pos.2 hY
  refine div_neg_of_neg_of_pos ?_ (by positivity)
  have zero : ∀ i ∈ S, 0 < 1 + 0 * (x i - m) := fun i _ => by simp
  have mv := N_moves (Y := Y) (u0 := onScale x m 0) (w0 := slopes x m 0) (u := onScale x m s) (w := slopes x m s) (d1 := d1) (d2 := d2) (U := U) (V := V)
    ((spread_le _).trans ((size_mono fun i hi => ?_).trans hd1)) ((spread_le _).trans ((size_mono fun i hi => ?_).trans hd2)) hU hV rfl
  · have := mul_neg_of_neg_of_pos hN p2
    have e : (N S (onScale x m 0) (slopes x m 0) Y / √(cov S Y Y) + 2 * d2 * U ^ 2 + 4 * d1 * U * V) * √(cov S Y Y) =
        N S (onScale x m 0) (slopes x m 0) Y + (2 * d2 * U ^ 2 + 4 * d1 * U * V) * √(cov S Y Y) := by field_simp; ring
    rw [e] at this
    exact mv.trans_lt this
  · have a := y_falls (zero i hi) (inside s hs i hi) hs.1
    have b := y_falls (inside s hs i hi) (h1 i hi) hs.2
    unfold onScale
    rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith
  · unfold slopes
    rcases le_total 0 (x i - m) with h | h
    · have a := y1_up (zero i hi) (inside s hs i hi) hs.1 h
      have b := y1_up (inside s hs i hi) (h1 i hi) hs.2 h
      rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith
    · have a := y1_down (zero i hi) (inside s hs i hi) hs.1 h
      have b := y1_down (inside s hs i hi) (h1 i hi) hs.2 h
      rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith

end Surpyval.OtherMeasuresPlotCeiling

#print axioms Surpyval.OtherMeasuresPlotCeiling.plot_piece_ceiling
#print axioms Surpyval.OtherMeasuresPlotCeiling.plot_last_piece
#print axioms Surpyval.OtherMeasuresPlotCeiling.plot_first_piece_falls
