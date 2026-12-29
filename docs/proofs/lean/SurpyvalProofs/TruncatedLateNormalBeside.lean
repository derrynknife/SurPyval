import SurpyvalProofs.TruncatedLateNormalBend
import SurpyvalProofs.TruncatedLateNormalPeak

/-!
# A zero of the slope beside the fit

What "verified" rests on for a Normal or a LogNormal with failures and units still running of which some were first watched late: the section "A zero beside the fit" of `surpyval/univariate/parametric/fitters/one_peak.py`, with Theorem 8a of `docs/proofs/truncated.rst`.

The numbers are those of `_short_by` there, in exact arithmetic (its `lost` and `blurred` are allowances for rounding, here 0): `size` is the length of a row in standard errors, `short` that of the slope, `offB` that of `β` over `β`, `third` the `bend` of the code, and `Beside` its two conditions. Then there is a best answer in the circle of ten times `short`, and the log-likelihood is `gapOf` below it at most (`late_normal_beside`, `late_lognormal_beside`). The page of the module has Brouwer's theorem; the highest place of the circle does it too.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLateNormalBeside

open TruncatedLateNormalCurve TruncatedLateNormalRidge TruncatedLateNormalBend TruncatedLateNormalPeak

variable {ι : Type*} [Fintype ι] {W : ι → Life} {b c : ℝ}

/-! ## The third slope along a line -/

noncomputable def Life.third (w : Life) (b c h k : ℝ) : ℝ :=
  w.f * (2 * h ^ 3 / b ^ 3 + (h * w.y + k) ^ 3 * h2 (b * w.y + c)) - w.n * ((h * w.y + k) ^ 3 * h2 (b * w.y + c) - atStart w.u fun u => (h * u + k) ^ 3 * h2 (b * u + c))

lemma along3 (w : Life) {b c h k t : ℝ} (hb : 0 < b + t * h) : HasDerivAt (fun t => h ^ 2 * w.bb (b + t * h) (c + t * k) + 2 * h * k * w.bc (b + t * h) (c + t * k) + k ^ 2 * w.cc (b + t * h) (c + t * k)) (Life.third w (b + t * h) (c + t * k) h k) t := by
  obtain ⟨n, f, y, u⟩ := w
  have db : HasDerivAt (fun t => b + t * h) h t := (((hasDerivAt_id t).mul_const h).const_add b).congr_deriv (by ring)
  have z := line_d b c h k y t
  have dH := (hasDeriv_h1 ((b + t * h) * y + (c + t * k))).comp t z
  have a := ((((hasDerivAt_const t (1:ℝ)).div (db.pow 2) (pow_ne_zero 2 hb.ne')).neg.const_mul (h ^ 2)).add ((dH.sub_const 1).const_mul ((h * y + k) ^ 2))).const_mul f
  cases u with
  | none =>
    refine ((a.sub ((dH.const_mul ((h * y + k) ^ 2)).const_mul n)).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv ?_
    · simp only [Life.bb, Life.bc, Life.cc, atStart, Option.elim, Pi.sub_apply, Pi.add_apply, Pi.neg_apply, Pi.div_apply, Pi.pow_apply, Function.comp]; ring
    · simp only [Life.third, atStart, Option.elim, Pi.pow_apply]; push_cast; field_simp; ring
  | some u =>
    have dU := (hasDeriv_h1 ((b + t * h) * u + (c + t * k))).comp t (line_d b c h k u t)
    refine ((a.sub (((dH.const_mul ((h * y + k) ^ 2)).sub (dU.const_mul ((h * u + k) ^ 2))).const_mul n)).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv ?_
    · simp only [Life.bb, Life.bc, Life.cc, atStart, Option.elim, Pi.sub_apply, Pi.add_apply, Pi.neg_apply, Pi.div_apply, Pi.pow_apply, Function.comp]; ring
    · simp only [Life.third, atStart, Option.elim, Pi.pow_apply]; push_cast; field_simp; ring

/-! ## The lengths -/

/-- Minus the second slopes, and their determinant. -/
noncomputable def det (W : ι → Life) (b c : ℝ) : ℝ := Bb W b c * Cc W b c - Bc W b c ^ 2

/-- The length of `(x, y)` in standard errors: the root of `(x, y) H⁻¹ (x, y)'`. -/
noncomputable def size (W : ι → Life) (b c x y : ℝ) : ℝ := √((-Cc W b c * x ^ 2 + 2 * Bc W b c * x * y - Bb W b c * y ^ 2) / det W b c)

/-- `short` of the code: the length of the slope. -/
noncomputable def short (W : ι → Life) (b c : ℝ) : ℝ := size W b c (Sb W b c) (Sc W b c)

/-- `of_b` of the code. -/
noncomputable def offB (W : ι → Life) (b c : ℝ) : ℝ := size W b c 1 0 / b

/-- `bend` of the code: more than the third slope along any line of the length 1. -/
noncomputable def third (W : ι → Life) (b c : ℝ) : ℝ :=
  2.8 * (∑ i, (W i).f) * offB W b c ^ 3 + 0.3 * ∑ i, (((W i).n - (W i).f) * size W b c (W i).y 1 ^ 3 + atStart (W i).u fun u => (W i).n * size W b c u 1 ^ 3)

/-- What the code asks: second slopes that are positive, and the two conditions on the circle of ten times `short`. -/
structure Beside (W : ι → Life) (b c : ℝ) : Prop where
  pos : 0 < b
  low : Bb W b c < 0
  det : 0 < det W b c
  near : 10 * short W b c * offB W b c < 0.1
  inward : short W b c + 0.5 * third W b c * (10 * short W b c) ^ 2 ≤ 0.5 * (10 * short W b c)

/-- How far below the best it can be, as the code has it. -/
noncomputable def gapOf (W : ι → Life) (b c : ℝ) : ℝ := 0.5 * short W b c ^ 2 / (1 - third W b c * (10 * short W b c))

lemma Beside.cc (H : Beside W b c) : Cc W b c < 0 := by
  have := H.det; have := H.low
  unfold TruncatedLateNormalBeside.det at *
  by_contra h
  push Not at h
  nlinarith [mul_nonneg h (neg_nonneg.2 H.low.le), sq_nonneg (Bc W b c)]

/-- `(x, y)` along `(h, k)` is at most its length times that of the step. -/
lemma size_le (H : Beside W b c) (x y h k : ℝ) : |x * h + y * k| ≤ size W b c x y * √(-bend W b c h k) := by
  have hd := H.det
  have hc := H.cc
  have ha := H.low
  have q1 : 0 ≤ -Cc W b c * x ^ 2 + 2 * Bc W b c * x * y - Bb W b c * y ^ 2 := by
    have : -Cc W b c * (-Cc W b c * x ^ 2 + 2 * Bc W b c * x * y - Bb W b c * y ^ 2) = (Cc W b c * x - Bc W b c * y) ^ 2 + det W b c * y ^ 2 := by unfold TruncatedLateNormalBeside.det; ring
    exact nonneg_of_mul_nonneg_right (by rw [this]; positivity) (neg_pos.2 hc)
  rw [size, ← sqrt_mul (div_nonneg q1 hd.le), ← sqrt_sq_eq_abs]
  refine sqrt_le_sqrt ?_
  rw [div_mul_eq_mul_div, le_div_iff₀ hd]
  have : (-Cc W b c * x ^ 2 + 2 * Bc W b c * x * y - Bb W b c * y ^ 2) * -bend W b c h k - (x * h + y * k) ^ 2 * det W b c =
      (x * (Bc W b c * h + Cc W b c * k) - y * (Bb W b c * h + Bc W b c * k)) ^ 2 := by unfold bend TruncatedLateNormalBeside.det; ring
  nlinarith [sq_nonneg (x * (Bc W b c * h + Cc W b c * k) - y * (Bb W b c * h + Bc W b c * k))]

lemma size_nonneg (x y : ℝ) : 0 ≤ size W b c x y := sqrt_nonneg _

lemma bend_nonpos (H : Beside W b c) (h k : ℝ) : 0 ≤ -bend W b c h k := by
  have hd := H.det
  have : -Cc W b c * -bend W b c h k = (Bc W b c * h + Cc W b c * k) ^ 2 + det W b c * h ^ 2 := by unfold bend TruncatedLateNormalBeside.det; ring
  exact nonneg_of_mul_nonneg_right (by rw [this]; positivity) (neg_pos.2 H.cc)

lemma cube_le {a b : ℝ} (h : |a| ≤ b) : |a ^ 3| ≤ b ^ 3 := by rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) h 3

/-- The third slope inside the circle. -/
lemma third_le (hW : ∀ i, (W i).Legal) (H : Beside W b c) {h k t : ℝ} (hr : √(-bend W b c h k) ≤ 10 * short W b c) (ht : t ∈ Icc (0:ℝ) 1) :
    0 < b + t * h ∧ ∑ i, Life.third (W i) (b + t * h) (c + t * k) h k ≤ third W b c * √(-bend W b c h k) ^ 3 := by
  set ρ := √(-bend W b c h k) with hρ
  have ρ0 : 0 ≤ ρ := sqrt_nonneg _
  have hb := H.pos
  have o0 : 0 ≤ offB W b c := div_nonneg (size_nonneg _ _) hb.le
  have hh : |h| ≤ offB W b c * b * ρ := by
    have := size_le H 1 0 h k
    rw [offB, div_mul_cancel₀ _ hb.ne']; simpa using this
  have hsmall : offB W b c * ρ ≤ 0.1 := by
    have := mul_le_mul_of_nonneg_left hr o0
    have := H.near; linarith
  have hh2 : |h| ≤ 0.1 * b := hh.trans (by nlinarith)
  have hb' : 0.9 * b ≤ b + t * h := by
    have := abs_le.1 hh2
    have : -(0.1 * b) ≤ t * h := by nlinarith [ht.1, ht.2]
    linarith
  have hp : 0 < b + t * h := lt_of_lt_of_le (by positivity) hb'
  refine ⟨hp, ?_⟩
  have h3 : 2 * h ^ 3 / (b + t * h) ^ 3 ≤ 2.8 * (offB W b c * ρ) ^ 3 := by
    rw [div_le_iff₀ (by positivity)]
    have a1 := (le_abs_self _).trans (cube_le hh)
    have a2 := pow_le_pow_left₀ (by positivity) hb' 3
    have a3 := mul_le_mul_of_nonneg_left a2 (show 0 ≤ (offB W b c * ρ) ^ 3 by positivity)
    have a4 : 0 ≤ (offB W b c * ρ) ^ 3 * b ^ 3 := by positivity
    have e : (offB W b c * b * ρ) ^ 3 = (offB W b c * ρ) ^ 3 * b ^ 3 := by ring
    rw [e] at a1
    have e2 : (offB W b c * ρ) ^ 3 * (0.9 * b) ^ 3 = 0.729 * ((offB W b c * ρ) ^ 3 * b ^ 3) := by ring
    rw [e2] at a3
    nlinarith
  have row : ∀ (n y z : ℝ), 0 ≤ n → |n * ((h * y + k) ^ 3 * h2 z)| ≤ 0.3 * (n * size W b c y 1 ^ 3) * ρ ^ 3 := fun n y z hn => by
    have s := size_le H y 1 h k
    rw [show y * h + 1 * k = h * y + k by ring] at s
    have a1 := cube_le s
    obtain ⟨b1, b2⟩ := hazard_bend_small z
    rw [abs_mul, abs_mul, abs_of_nonneg hn, abs_of_pos b1]
    have := mul_le_mul a1 b2 b1.le (by have := size_nonneg (W := W) (b := b) (c := c) y 1; positivity)
    calc n * (|(h * y + k) ^ 3| * h2 z) ≤ n * ((size W b c y 1 * ρ) ^ 3 * (3 / 10)) := mul_le_mul_of_nonneg_left this hn
      _ = _ := by ring
  have each : ∀ i, Life.third (W i) (b + t * h) (c + t * k) h k ≤ (2.8 * (W i).f * offB W b c ^ 3 + 0.3 * (((W i).n - (W i).f) * size W b c (W i).y 1 ^ 3 + atStart (W i).u fun u => (W i).n * size W b c u 1 ^ 3)) * ρ ^ 3 := fun i => by
    have f0 := Life.f_nonneg (hW i)
    have fn : 0 ≤ (W i).n - (W i).f := by
      have := (hW i).1
      rcases (hW i).2 with e | e
      · rw [e.1]; simp
      · rw [e.1]; linarith
    have a := mul_le_mul_of_nonneg_left h3 f0
    have r1 := (abs_le.1 (row _ (W i).y ((b + t * h) * (W i).y + (c + t * k)) fn)).1
    have r2 : (W i).n * (atStart (W i).u fun u => (h * u + k) ^ 3 * h2 ((b + t * h) * u + (c + t * k))) ≤ 0.3 * (atStart (W i).u fun u => (W i).n * size W b c u 1 ^ 3) * ρ ^ 3 := by
      cases (W i).u with
      | none => simp [atStart]
      | some u => exact (abs_le.1 (row _ u _ (hW i).1.le)).2
    unfold Life.third
    have e : (offB W b c * ρ) ^ 3 = offB W b c ^ 3 * ρ ^ 3 := by ring
    rw [e] at a
    linarith
  refine (Finset.sum_le_sum fun i _ => each i).trans (le_of_eq ?_)
  rw [← Finset.sum_mul, Finset.sum_add_distrib, ← Finset.mul_sum, third, ← Finset.sum_mul, ← Finset.mul_sum]

/-! ## Along a line from the fit -/

/-- From a bound of the slope to one of the function. -/
lemma below_of_slope {f f' g g' : ℝ → ℝ} (hf : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt f (f' t) t) (hg : ∀ t, HasDerivAt g (g' t) t) (h : ∀ t ∈ Icc (0:ℝ) 1, f' t ≤ g' t) (h0 : f 0 ≤ g 0) : ∀ t ∈ Icc (0:ℝ) 1, f t ≤ g t := by
  have anti : AntitoneOn (fun t => f t - g t) (Icc 0 1) := antitoneOn_of_deriv_nonpos (convex_Icc 0 1) (fun t ht => ((hf t ht).sub (hg t)).continuousAt.continuousWithinAt)
    (fun t ht => ((hf t (interior_subset ht)).sub (hg t)).differentiableAt.differentiableWithinAt) fun t ht => by
      have := ((hf t (interior_subset ht)).sub (hg t)).deriv
      have e : deriv (fun t => f t - g t) t = f' t - g' t := this
      rw [e]; linarith [h t (interior_subset ht)]
  intro t ht
  have := anti ⟨le_rfl, zero_le_one⟩ ht ht.1
  simp only at this; linarith

lemma radial (hW : ∀ i, (W i).Legal) (H : Beside W b c) {h k : ℝ} (hr : √(-bend W b c h k) ≤ 10 * short W b c) :
    (∀ t ∈ Icc (0:ℝ) 1, 0 < b + t * h) ∧
    h * Sb W (b + h) (c + k) + k * Sc W (b + h) (c + k) ≤ short W b c * √(-bend W b c h k) - √(-bend W b c h k) ^ 2 + third W b c * √(-bend W b c h k) ^ 3 / 2 ∧
    lik W (b + h) (c + k) ≤ lik W b c + short W b c * √(-bend W b c h k) - √(-bend W b c h k) ^ 2 / 2 + third W b c * √(-bend W b c h k) ^ 3 / 6 := by
  set ρ := √(-bend W b c h k) with hρ
  have ρ2 : ρ ^ 2 = -bend W b c h k := sq_sqrt (bend_nonpos H h k)
  set κ := third W b c * ρ ^ 3 with hκ
  have T := fun t (ht : t ∈ Icc (0:ℝ) 1) => third_le hW H hr ht
  have d3 : ∀ t ∈ Icc (0:ℝ) 1, HasDerivAt (fun t => bend W (b + t * h) (c + t * k) h k) (∑ i, Life.third (W i) (b + t * h) (c + t * k) h k) t := fun t ht => by
    refine (HasDerivAt.fun_sum fun i _ => along3 (W i) (T t ht).1).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    simp only [bend, Bb, Bc, Cc, Finset.mul_sum, Finset.sum_add_distrib]
  have s0 : h * Sb W b c + k * Sc W b c ≤ short W b c * ρ := by
    have := (le_abs_self _).trans (size_le H (Sb W b c) (Sc W b c) h k)
    unfold short; linarith
  have b2 := below_of_slope (g := fun t => -ρ ^ 2 + κ * t) (g' := fun _ => κ) d3 (fun t => (((hasDerivAt_id t).const_mul κ).const_add _).congr_deriv (by ring)) (fun t ht => (T t ht).2) (by simp [ρ2])
  have b1 := below_of_slope (g := fun t => short W b c * ρ - ρ ^ 2 * t + κ * t ^ 2 / 2) (g' := fun t => -ρ ^ 2 + κ * t) (fun t ht => lik_along2 (T t ht).1)
    (fun t => (((((hasDerivAt_id t).const_mul (ρ ^ 2)).const_sub _).add (((hasDerivAt_pow 2 t).const_mul κ).div_const 2))).congr_deriv (by push_cast; ring)) b2 (by simpa using s0)
  have b0 := below_of_slope (g := fun t => lik W b c + short W b c * ρ * t - ρ ^ 2 * t ^ 2 / 2 + κ * t ^ 3 / 6) (g' := fun t => short W b c * ρ - ρ ^ 2 * t + κ * t ^ 2 / 2) (fun t ht => lik_along (T t ht).1)
    (fun t => (((((hasDerivAt_id t).const_mul (short W b c * ρ)).const_add _).sub (((hasDerivAt_pow 2 t).const_mul (ρ ^ 2)).div_const 2)).add (((hasDerivAt_pow 3 t).const_mul κ).div_const 6)).congr_deriv (by push_cast; ring)) b1 (by simp)
  refine ⟨fun t ht => (T t ht).1, ?_, ?_⟩
  · have := b1 1 ⟨zero_le_one, le_rfl⟩; simp only [one_mul, mul_one, one_pow] at this; exact this
  · have := b0 1 ⟨zero_le_one, le_rfl⟩; simp only [one_mul, mul_one, one_pow] at this; exact this

/-! ## The circle -/

/-- The circle of ten times `short`, in standard errors. -/
def Circle (W : ι → Life) (b c : ℝ) : Set (ℝ × ℝ) := {d | √(-bend W b c d.1 d.2) ≤ 10 * short W b c}

lemma cont_root (W : ι → Life) (b c : ℝ) : Continuous fun d : ℝ × ℝ => √(-bend W b c d.1 d.2) := by unfold bend; fun_prop

lemma cont_line (W : ι → Life) (b c h k h' k' : ℝ) : Continuous fun t : ℝ => √(-bend W b c (h + t * h') (k + t * k')) := by unfold bend; fun_prop

lemma circle_compact (H : Beside W b c) : IsCompact (Circle W b c) := by
  refine (isCompact_Icc.prod isCompact_Icc).of_isClosed_subset (isClosed_le (cont_root W b c) continuous_const)
    (s := Icc (-(size W b c 1 0 * (10 * short W b c))) (size W b c 1 0 * (10 * short W b c)) ×ˢ Icc (-(size W b c 0 1 * (10 * short W b c))) (size W b c 0 1 * (10 * short W b c))) fun d hd => ?_
  have hd : √(-bend W b c d.1 d.2) ≤ 10 * short W b c := hd
  have a := (size_le H 1 0 d.1 d.2).trans (mul_le_mul_of_nonneg_left hd (size_nonneg _ _))
  have b := (size_le H 0 1 d.1 d.2).trans (mul_le_mul_of_nonneg_left hd (size_nonneg _ _))
  simp only [one_mul, zero_mul, add_zero, zero_add] at a b
  exact ⟨abs_le.1 a, abs_le.1 b⟩

lemma third_nonneg (hW : ∀ i, (W i).Legal) (hb : 0 < b) : 0 ≤ third W b c := by
  have o0 : 0 ≤ offB W b c := div_nonneg (size_nonneg _ _) hb.le
  have a : 0 ≤ ∑ i, (W i).f := Finset.sum_nonneg fun i _ => Life.f_nonneg (hW i)
  have b : 0 ≤ ∑ i, (((W i).n - (W i).f) * size W b c (W i).y 1 ^ 3 + atStart (W i).u fun u => (W i).n * size W b c u 1 ^ 3) := Finset.sum_nonneg fun i _ => by
    have hn := (hW i).1
    have fn : 0 ≤ (W i).n - (W i).f := by
      rcases (hW i).2 with e | e
      · rw [e.1]; simp
      · rw [e.1]; linarith
    refine add_nonneg (mul_nonneg fn (pow_nonneg (size_nonneg _ _) 3)) ?_
    cases (W i).u with
    | none => exact le_rfl
    | some u => exact mul_nonneg hn.le (pow_nonneg (size_nonneg _ _) 3)
  unfold third; positivity

/-- The last step of it, in numbers. -/
lemma gap_numbers {S K r ρ : ℝ} (K0 : 0 ≤ K) (ρ0 : 0 ≤ ρ) (hρ : ρ ≤ r) (g0 : 0 < 1 - K * r) : S * ρ - ρ ^ 2 / 2 + K * ρ ^ 3 / 6 ≤ 0.5 * S ^ 2 / (1 - K * r) := by
  have a1 : K * ρ ^ 3 / 6 ≤ K * r * ρ ^ 2 / 2 := by
    have := mul_le_mul_of_nonneg_left hρ (mul_nonneg K0 (sq_nonneg ρ))
    have := mul_nonneg K0 (pow_nonneg ρ0 3)
    nlinarith
  have a2 : S * ρ - (1 - K * r) * ρ ^ 2 / 2 ≤ 0.5 * S ^ 2 / (1 - K * r) := by
    rw [le_div_iff₀ g0]
    nlinarith [sq_nonneg (S - (1 - K * r) * ρ)]
  linarith

attribute [local irreducible] lik Sb Sc Bb Bc Cc

/-- **A zero beside the fit**, for the rows on the line: there is a flat place in the circle, and the log-likelihood there is at most `gapOf` higher. -/
theorem flat_beside (hW : ∀ i, (W i).Legal) (H : Beside W b c) : ∃ b' c', 0 < b' ∧ Sb W b' c' = 0 ∧ Sc W b' c' = 0 ∧ lik W b' c' ≤ lik W b c + gapOf W b c := by
  have hb := H.pos
  set r := 10 * short W b c with hr
  have sh0 : 0 ≤ short W b c := size_nonneg _ _
  have r0 : 0 ≤ r := by positivity
  have K0 := third_nonneg (c := c) hW hb
  have inw : short W b c + third W b c * r ^ 2 / 2 ≤ r / 2 := by have := H.inward; linarith
  rcases sh0.eq_or_lt with h0 | h0
  · -- the slope is 0 there
    have a := size_le H (Sb W b c) (Sc W b c) 1 0
    have b1 := size_le H (Sb W b c) (Sc W b c) 0 1
    rw [show size W b c (Sb W b c) (Sc W b c) = 0 from h0.symm, zero_mul] at a b1
    refine ⟨b, c, hb, by simpa using abs_nonpos_iff.1 a, by simpa using abs_nonpos_iff.1 b1, ?_⟩
    unfold gapOf; rw [← h0]; simp
  have Kr : third W b c * r ≤ 0.8 := by
    have : r * (third W b c * r) ≤ r * 0.8 := by have : short W b c = r / 10 := by rw [hr]; ring
                                                 nlinarith
    exact le_of_mul_le_mul_left this (by positivity)
  have inside : ∀ d ∈ Circle W b c, 0 < b + d.1 := fun d hd => by simpa using (radial hW H hd).1 1 ⟨zero_le_one, le_rfl⟩
  have cL : ContinuousOn (fun d : ℝ × ℝ => lik W (b + d.1) (c + d.2)) (Circle W b c) :=
    ContinuousOn.comp (g := fun q : ℝ × ℝ => lik W q.1 q.2) (f := fun d : ℝ × ℝ => (b + d.1, c + d.2)) (cont_all W).1 (by fun_prop) fun d hd => inside d hd
  have z : ((0, 0) : ℝ × ℝ) ∈ Circle W b c := by show √(-bend W b c 0 0) ≤ r; simp [bend]; exact r0
  obtain ⟨⟨h, k⟩, hd, hmax⟩ := (circle_compact H).exists_isMaxOn ⟨_, z⟩ cL
  have hmax := isMaxOn_iff.1 hmax
  have hρ : √(-bend W b c h k) ≤ r := hd
  obtain ⟨pos, slope, val⟩ := radial hW H hρ
  set ρ := √(-bend W b c h k) with eρ
  have ρ0 : 0 ≤ ρ := sqrt_nonneg _
  have b1 : 0 < b + h := inside _ hd
  have scale : ∀ t : ℝ, 0 ≤ t → √(-bend W b c (t * h) (t * k)) = t * ρ := fun t ht => by
    have : -bend W b c (t * h) (t * k) = t ^ 2 * -bend W b c h k := by unfold bend; ring
    rw [this, sqrt_mul (sq_nonneg t), sqrt_sq ht]
  -- it is not on the border: there the way back is up
  have inn : ρ < r := by
    refine lt_of_le_of_ne hρ fun e => ?_
    rw [e] at slope
    have neg : h * Sb W (b + h) (c + k) + k * Sc W (b + h) (c + k) < 0 := by nlinarith
    have d := lik_along (W := W) (b := b) (c := c) (h := h) (k := k) (t := 1) (by simpa using b1)
    rw [one_mul, one_mul] at d
    have sl := (hasDerivAt_iff_tendsto_slope.1 d).eventually (gt_mem_nhds neg)
    have sl := sl.filter_mono (nhdsWithin_mono (1:ℝ) (s := Iio 1) (t := {1}ᶜ) fun x hx => (show x < 1 from hx).ne)
    obtain ⟨t, ⟨t1, t2⟩, t3⟩ := ((sl.and (eventually_nhdsWithin_of_eventually_nhds (lt_mem_nhds (show (0:ℝ) < 1 from one_pos)))).and (self_mem_nhdsWithin (s := Iio (1:ℝ)))).exists
    have t3 : t < 1 := t3
    have mem : (t * h, t * k) ∈ Circle W b c := by show √(-bend W b c (t * h) (t * k)) ≤ r; rw [scale t t2.le]; nlinarith
    have := hmax _ mem
    simp only at this
    rw [slope_def_field, div_neg_iff] at t1
    simp only [one_mul] at t1
    rcases t1 with t1 | t1
    · linarith [t1.1]
    · linarith [t1.2]
  -- so it is flat
  have key : ∀ h' k' : ℝ, h' * Sb W (b + h) (c + k) + k' * Sc W (b + h) (c + k) = 0 := fun h' k' => by
    have d := lik_along (W := W) (b := b + h) (c := c + k) (h := h') (k := k') (t := 0) (by simpa using b1)
    have mx : IsLocalMax (fun t => lik W (b + h + t * h') (c + k + t * k')) 0 := by
      have cc : Continuous fun t : ℝ => √(-bend W b c (h + t * h') (k + t * k')) := cont_line W b c h k h' k'
      filter_upwards [cc.continuousAt.eventually (gt_mem_nhds (show √(-bend W b c (h + 0 * h') (k + 0 * k')) < r by simpa using inn))] with t ht
      have := hmax (h + t * h', k + t * k') ht.le
      simp only at this
      simpa [add_assoc] using this
    simpa using mx.hasDerivAt_eq_zero d
  have k1 := key 1 0
  have k2 := key 0 1
  simp only [one_mul, zero_mul, add_zero, zero_add] at k1 k2
  refine ⟨b + h, c + k, b1, k1, k2, val.trans ?_⟩
  -- and not much higher
  have g0 : 0 < 1 - third W b c * r := by linarith
  have := gap_numbers (S := short W b c) K0 ρ0 hρ g0
  unfold gapOf
  rw [← hr]
  linarith

/-! ## The Normal and the LogNormal -/

section Laws

variable {D : ι → LineRow}

/-- **What "verified" rests on** for a Normal with late entry (`one_peak.py`, "A zero beside the fit", with Theorem 8a of truncated.rst): there is a best answer, the only flat place, and the log-likelihood of the fit is at most `gapOf` below it. -/
theorem late_normal_beside (hD : ∀ i, LateRow (D i)) (hf : ∃ i, FailedRow (D i)) {m s : ℝ} (hs : 0 < s) (H : Beside (fun i => life (D i)) (1 / s) (-m / s)) :
    ∃ m' s', 0 < s' ∧ (∀ x y, 0 < y → (x, y) ≠ (m', s') → lateLik D x y < lateLik D m' s') ∧ lateLik D m' s' ≤ lateLik D m s + gapOf (fun i => life (D i)) (1 / s) (-m / s) := by
  obtain ⟨b, c, hb, e1, e2, h⟩ := flat_beside (fun i => life_legal (hD i)) H
  have p : 0 < 1 / b := by positivity
  have ec : -(-c / b) / (1 / b) = c := by field_simp
  refine ⟨-c / b, 1 / b, p, fun x y hy hne => ?_, ?_⟩
  · obtain ⟨i, hi⟩ := hf
    rw [lateLik_eq hD _ hy, lateLik_eq hD _ p, ec, one_div_one_div]
    refine late_normal_ridge_best (fun i => life_legal (hD i)) ⟨i, life_failed (hD i) hi⟩ hb e1 e2 (by positivity) fun e => hne ?_
    obtain ⟨g1, g2⟩ := Prod.mk.inj e
    have := hy.ne'
    rw [← g1, ← g2]
    ext <;> simp; field_simp
  · rw [lateLik_eq hD _ hs, lateLik_eq hD _ p, ec, one_div_one_div]; exact h

/-- The same for the LogNormal, the numbers those of the logs of the ages. -/
theorem late_lognormal_beside {D : ι → Row} (hD : ∀ i, (D i).Legal) (hF : ∀ i, (D i).Followed) (hf : ∃ i, 0 < (D i).failed) {m s : ℝ} (hs : 0 < s) (H : Beside (fun i => life (D i).onLog) (1 / s) (-m / s)) :
    ∃ m' s', 0 < s' ∧ (∀ x y, 0 < y → (x, y) ≠ (m', s') → lateLogLik D x y < lateLogLik D m' s') ∧ lateLogLik D m' s' ≤ lateLogLik D m s + gapOf (fun i => life (D i).onLog) (1 / s) (-m / s) := by
  obtain ⟨i, hi⟩ := hf
  obtain ⟨m', s', h1, h2, h3⟩ := late_normal_beside (D := fun i => (D i).onLog) (fun i => (late_onLog (hD i) (hF i)).1) ⟨i, (late_onLog (hD i) (hF i)).2 hi⟩ hs H
  refine ⟨m', s', h1, fun x y hy hne => ?_, ?_⟩
  · rw [lateLogLik_eq, lateLogLik_eq]; linarith [h2 x y hy hne]
  · rw [lateLogLik_eq, lateLogLik_eq]; linarith

end Laws

end Surpyval.TruncatedLateNormalBeside

#print axioms Surpyval.TruncatedLateNormalBeside.flat_beside
#print axioms Surpyval.TruncatedLateNormalBeside.late_normal_beside
#print axioms Surpyval.TruncatedLateNormalBeside.late_lognormal_beside
