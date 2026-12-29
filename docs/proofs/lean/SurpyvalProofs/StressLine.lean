import SurpyvalProofs.SpreadCeiling

/-!
# `AcceleratedLife`: a life that is a line in one stress

The model of the last part of `docs/proofs/additive_distributional.rst`, and Theorems L1 (`stress_ceiling`, `stress_ceiling_held`), L2 (`stress_range`, `stress_range_low`, `stress_range_high`) and L3
(`stress_best_exists`). The scale of the law (the median of a LogNormal) is a line in the stress, above 0 at every stress tested. The stress is `w`, measured from the lowest, 0, to the highest, 1. The scales at these two, `α0` and `α1`, are any
two numbers above 0, and the scale at `w` is `(1 - w) α0 + w α1`. With `α0 = c (1 - t)` and `α1 = c t` it is `c ρ(t)`.

`b` is one over the spread of the log age, a Weibull's shape. For an Exponential it is held at 1.
-/

open Real Set Filter Topology

namespace Surpyval.StressLine

open SpreadLaws SpreadBest SpreadCeiling

/-- The data: weights, log ages, stresses from 0 to 1, and what is known of each unit at its age. -/
structure StressData (ι : Type*) where
  n : ι → ℝ
  y : ι → ℝ
  w : ι → ℝ
  known : ι → Known

variable {ι : Type*} [Fintype ι]

/-- The data make sense: weights above 0, stresses from 0 to 1, and a failure at a known age. -/
structure StressData.Legal (D : StressData ι) : Prop where
  n_pos : ∀ i, 0 < D.n i
  w_mem : ∀ i, 0 ≤ D.w i ∧ D.w i ≤ 1
  some_failed : ∃ i, D.known i = .failed

/-- The weight of the failures. -/
noncomputable def StressData.R (D : StressData ι) : ℝ := open Classical in ∑ i with D.known i = .failed, D.n i

lemma stress_R_pos {D : StressData ι} (hD : D.Legal) : 0 < D.R := by
  obtain ⟨j, hj⟩ := hD.some_failed
  exact Finset.sum_pos (fun i _ => hD.n_pos i) ⟨j, by simp [hj]⟩

/-- The scale at the stress `w`. -/
def lifeAt (α0 α1 w : ℝ) : ℝ := (1 - w) * α0 + w * α1

/-- The log-likelihood, but for a constant of the data: `R log b`, and what each row adds at `b (y - log A)`, with `A` the scale at its stress. -/
noncomputable def lifeLik (L : SpreadLaw) (D : StressData ι) (α0 α1 b : ℝ) : ℝ :=
  D.R * log b + ∑ i, D.n i * L.add (D.known i) (b * (D.y i - log (lifeAt α0 α1 (D.w i))))

/-- The members: scales above 0, and `b > 0`, or `b = 1` if it is held. -/
def Member (held : Prop) (α0 α1 b : ℝ) : Prop := 0 < α0 ∧ 0 < α1 ∧ 0 < b ∧ (held → b = 1)

/-- A best answer. -/
def IsStressBest (L : SpreadLaw) (D : StressData ι) (held : Prop) (α0 α1 b : ℝ) : Prop :=
  Member held α0 α1 b ∧ ∀ α0' α1' b', Member held α0' α1' b' → lifeLik L D α0' α1' b' ≤ lifeLik L D α0 α1 b

/-- `ρ(t)` and `r(t)` of the page, at the stress `w`. -/
def rho (w t : ℝ) : ℝ := (1 - t) * (1 - w) + t * w
noncomputable def r (w t : ℝ) : ℝ := log (rho w t)

lemma rho_pos {w t : ℝ} (hw : 0 ≤ w ∧ w ≤ 1) (ht : 0 < t ∧ t < 1) : 0 < rho w t := by
  unfold rho
  rcases hw.1.eq_or_lt with h | h
  · rw [← h]; nlinarith [ht.2]
  · nlinarith [mul_pos ht.1 h, mul_nonneg (sub_pos.2 ht.2).le (sub_nonneg.2 hw.2)]

/-- The log-likelihood in the page's coordinates `t`, `a = b log c` and `b`. -/
noncomputable def tLik (L : SpreadLaw) (D : StressData ι) (t a b : ℝ) : ℝ := D.R * log b + ∑ i, D.n i * L.add (D.known i) (b * (D.y i - r (D.w i) t) - a)

/-- Each line above 0 at the lowest and the highest stress is had once: `c` is the sum of the two scales, and `t` the share of the second. -/
lemma life_t (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) {c t b : ℝ} (hc : 0 < c) (ht : 0 < t ∧ t < 1) :
    lifeLik L D (c * (1 - t)) (c * t) b = tLik L D t (b * log c) b := by
  unfold lifeLik tLik
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have e : lifeAt (c * (1 - t)) (c * t) (D.w i) = c * rho (D.w i) t := by unfold lifeAt rho; ring
  rw [e, log_mul hc.ne' (rho_pos (hD.w_mem i) ht).ne', r]; congr 2; ring

lemma life_t' (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) {α0 α1 b : ℝ} (h0 : 0 < α0) (h1 : 0 < α1) :
    (0 < α1 / (α0 + α1) ∧ α1 / (α0 + α1) < 1) ∧ lifeLik L D α0 α1 b = tLik L D (α1 / (α0 + α1)) (b * log (α0 + α1)) b := by
  have hs : 0 < α0 + α1 := by linarith
  have ht : 0 < α1 / (α0 + α1) ∧ α1 / (α0 + α1) < 1 := ⟨div_pos h1 hs, by rw [div_lt_one hs]; linarith⟩
  refine ⟨ht, ?_⟩
  rw [← life_t L hD hs ht]
  congr 1 <;> field_simp
  ring

/-! ## Theorem L1 -/

/-- `K(t)` of the page. -/
noncomputable def K (D : StressData ι) (s : ι → ℝ) (t : ℝ) : ℝ := -∑ i, D.n i * s i * (D.y i - r (D.w i) t)

/-- The step of Theorem L1: numbers `s` with ceilings `P` for `l_i(z) - s_i z` bound the log-likelihood. -/
lemma stress_step (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) {s P : ι → ℝ} (hP : ∀ i, Caps (L.add (D.known i)) (s i) (P i)) (t a b : ℝ) :
    tLik L D t a b ≤ D.R * log b - b * K D s t - a * ∑ i, D.n i * s i + ∑ i, D.n i * P i := by
  have h1 : ∀ i, D.n i * L.add (D.known i) (b * (D.y i - r (D.w i) t) - a) ≤ D.n i * P i + D.n i * s i * (b * (D.y i - r (D.w i) t) - a) := fun i => by
    have := mul_le_mul_of_nonneg_left (hP i (b * (D.y i - r (D.w i) t) - a)) (hD.n_pos i).le; linarith
  have h2 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h1 i
  have e : ∑ i, D.n i * s i * (b * (D.y i - r (D.w i) t) - a) = -(b * K D s t) - a * ∑ i, D.n i * s i := by
    unfold K
    rw [mul_neg, neg_neg, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [Finset.sum_add_distrib, e] at h2
  unfold tLik; linarith

/-- **Theorem L1** of additive_distributional.rst. If `sum n s = 0` and `K(t) > 0`, the log-likelihood at `t` is, for all scales and `b`, at most `R log (R / K(t)) - R` and the sum of the `n ψ_i(s_i)`. -/
theorem stress_ceiling (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) {s P : ι → ℝ} (hP : ∀ i, Caps (L.add (D.known i)) (s i) (P i)) (hs : ∑ i, D.n i * s i = 0) {t : ℝ}
    (hK : 0 < K D s t) {a b : ℝ} (hb : 0 < b) : tLik L D t a b ≤ D.R * log (D.R / K D s t) - D.R + ∑ i, D.n i * P i := by
  have h1 := stress_step L hD hP t a b
  rw [hs, mul_zero, sub_zero] at h1
  linarith [log_line_le (stress_R_pos hD) hK hb]

/-- **Theorem L1** of additive_distributional.rst, with `b = 1` held: at most the sum of the `n ψ_i(s_i)` less `K(t)`, whatever the sign of `K(t)`. -/
theorem stress_ceiling_held (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) {s P : ι → ℝ} (hP : ∀ i, Caps (L.add (D.known i)) (s i) (P i)) (hs : ∑ i, D.n i * s i = 0) (t a : ℝ) :
    tLik L D t a 1 ≤ ∑ i, D.n i * P i - K D s t := by
  have h1 := stress_step L hD hP t a 1
  rw [hs, mul_zero, sub_zero, log_one, mul_zero] at h1
  linarith

/-! ## Theorem L2 -/

/-- `q_j` of the page: the sum of the `n s` at the stress `w`. -/
noncomputable def qAt (D : StressData ι) (s : ι → ℝ) (w : ℝ) : ℝ := ∑ i with D.w i = w, D.n i * s i

/-- `K(t)` by stresses. -/
lemma K_stresses (D : StressData ι) (s : ι → ℝ) (t : ℝ) : K D s t = -∑ i, D.n i * s i * D.y i + ∑ w ∈ Finset.univ.image D.w, qAt D s w * r w t := by
  have h1 : ∑ i, D.n i * s i * r (D.w i) t = ∑ w ∈ Finset.univ.image D.w, qAt D s w * r w t := by
    rw [← Finset.sum_fiberwise_of_maps_to (fun i _ => Finset.mem_image_of_mem D.w (Finset.mem_univ i))]
    refine Finset.sum_congr rfl fun w _ => ?_
    rw [qAt, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.1 hi).2]
  rw [← h1, K, ← Finset.sum_neg_distrib, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The tangent of `r` at `τ`. -/
noncomputable def tangent (w τ t : ℝ) : ℝ := r w τ + (2 * w - 1) / rho w τ * (t - τ)

lemma rho_line (w t τ : ℝ) : rho w t = rho w τ + (2 * w - 1) * (t - τ) := by unfold rho; ring

/-- `r` lies below its tangents. -/
lemma r_le_tangent {w t τ : ℝ} (ht : 0 < rho w t) (hτ : 0 < rho w τ) : r w t ≤ tangent w τ t := by
  have h1 := log_le_sub_one_of_pos (div_pos ht hτ)
  rw [log_div ht.ne' hτ.ne', rho_line w t τ] at h1
  have e : (rho w τ + (2 * w - 1) * (t - τ)) / rho w τ - 1 = (2 * w - 1) / rho w τ * (t - τ) := by field_simp; ring
  rw [e, ← rho_line w t τ] at h1
  unfold tangent r; linarith

/-- `r` is concave where `ρ` is above 0. -/
lemma r_concave {w x y a b : ℝ} (hx : 0 < rho w x) (hy : 0 < rho w y) (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) : a * r w x + b * r w y ≤ r w (a * x + b * y) := by
  have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) ha hb hab
  simp only [smul_eq_mul] at this
  have e : a * rho w x + b * rho w y = rho w (a * x + b * y) := by unfold rho; linear_combination (1 - w) * hab
  rw [e] at this; exact this

/-- `K` with some of its parts replaced: `f w t` stands for `q r(t)` at the stress `w`. -/
noncomputable def mended (D : StressData ι) (s : ι → ℝ) (f : ℝ → ℝ → ℝ) (t : ℝ) : ℝ := -∑ i, D.n i * s i * D.y i + ∑ w ∈ Finset.univ.image D.w, f w t

/-- The step of Theorem L2: if each part is concave between two places and at most `q r`, `K` between them is at least the smaller of the two values with these parts. -/
lemma range_step {D : StressData ι} {s : ι → ℝ} {f : ℝ → ℝ → ℝ} {t1 t2 t : ℝ} (ht1 : t1 ≤ t) (ht2 : t ≤ t2)
    (hconc : ∀ w ∈ Finset.univ.image D.w, ∀ a b, 0 ≤ a → 0 ≤ b → a + b = 1 → a * f w t1 + b * f w t2 ≤ f w (a * t1 + b * t2))
    (hle : ∀ w ∈ Finset.univ.image D.w, f w t ≤ qAt D s w * r w t) : min (mended D s f t1) (mended D s f t2) ≤ K D s t := by
  obtain ⟨a, b, ha, hb, hab, e⟩ : ∃ a b, 0 ≤ a ∧ 0 ≤ b ∧ a + b = 1 ∧ a * t1 + b * t2 = t := by
    rcases (ht1.trans ht2).eq_or_lt with h | h
    · exact ⟨1, 0, zero_le_one, le_rfl, by norm_num, by linarith⟩
    · have hd : 0 < t2 - t1 := sub_pos.2 h
      refine ⟨(t2 - t) / (t2 - t1), (t - t1) / (t2 - t1), div_nonneg (by linarith) hd.le, div_nonneg (by linarith) hd.le, by field_simp; ring, by field_simp; ring⟩
  have h1 : a * mended D s f t1 + b * mended D s f t2 ≤ mended D s f t := by
    unfold mended
    have h2 := Finset.sum_le_sum fun w hw => hconc w hw a b ha hb hab
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, e] at h2
    have e2 : -∑ i, D.n i * s i * D.y i = a * -∑ i, D.n i * s i * D.y i + b * -∑ i, D.n i * s i * D.y i := by rw [← add_mul, hab, one_mul]
    linarith
  have h2 : mended D s f t ≤ K D s t := by
    rw [K_stresses]; exact add_le_add le_rfl (Finset.sum_le_sum hle)
  have h3 : min (mended D s f t1) (mended D s f t2) = a * min (mended D s f t1) (mended D s f t2) + b * min (mended D s f t1) (mended D s f t2) := by rw [← add_mul, hab, one_mul]
  rw [h3]
  have h4 := mul_le_mul_of_nonneg_left (min_le_left (mended D s f t1) (mended D s f t2)) ha
  have h5 := mul_le_mul_of_nonneg_left (min_le_right (mended D s f t1) (mended D s f t2)) hb
  linarith

/-- The parts of Theorem L2: `q r(t)`, and where `q < 0` `q` times the tangent of `r` at a place `τ w`. -/
noncomputable def withTangents (D : StressData ι) (s : ι → ℝ) (τ : ℝ → ℝ) (w t : ℝ) : ℝ := if qAt D s w < 0 then qAt D s w * tangent w (τ w) t else qAt D s w * r w t

lemma tangents_concave {D : StressData ι} {s : ι → ℝ} {τ : ℝ → ℝ} {w t1 t2 : ℝ} (h1 : 0 < rho w t1) (h2 : 0 < rho w t2) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) :
    a * withTangents D s τ w t1 + b * withTangents D s τ w t2 ≤ withTangents D s τ w (a * t1 + b * t2) := by
  unfold withTangents
  split_ifs with h
  · refine le_of_eq ?_
    unfold tangent
    linear_combination (qAt D s w * (r w (τ w) - (2 * w - 1) / rho w (τ w) * τ w)) * hab
  · have := mul_le_mul_of_nonneg_left (r_concave h1 h2 ha hb hab) (not_lt.1 h)
    linarith

lemma tangents_le {D : StressData ι} {s : ι → ℝ} {τ : ℝ → ℝ} {w t : ℝ} (ht : 0 < rho w t) (hτ : 0 < rho w (τ w)) : withTangents D s τ w t ≤ qAt D s w * r w t := by
  unfold withTangents
  split_ifs with h
  · exact mul_le_mul_of_nonpos_left (r_le_tangent ht hτ) h.le
  · exact le_rfl

/-- **Theorem L2** of additive_distributional.rst. On `[t1, t2]`, `0 < t1` and `t2 < 1`, `K` is at least the smaller of its two values at the ends, with `q` times a tangent of `r` in the place of `q r` at each stress with `q < 0`. -/
theorem stress_range {D : StressData ι} (hD : D.Legal) (s : ι → ℝ) {τ : ℝ → ℝ} (hτ : ∀ w, 0 < τ w ∧ τ w < 1) {t1 t2 t : ℝ} (h1 : 0 < t1) (h2 : t2 < 1) (ht1 : t1 ≤ t) (ht2 : t ≤ t2) :
    min (mended D s (withTangents D s τ) t1) (mended D s (withTangents D s τ) t2) ≤ K D s t := by
  have hw : ∀ w ∈ Finset.univ.image D.w, 0 ≤ w ∧ w ≤ 1 := fun w hw => by obtain ⟨i, -, rfl⟩ := Finset.mem_image.1 hw; exact hD.w_mem i
  exact range_step ht1 ht2 (fun w hm a b ha hb hab => tangents_concave (rho_pos (hw w hm) ⟨h1, by linarith⟩) (rho_pos (hw w hm) ⟨by linarith, h2⟩) ha hb hab)
    fun w hm => tangents_le (rho_pos (hw w hm) ⟨by linarith, by linarith⟩) (rho_pos (hw w hm) (hτ w))

/-- The parts with that of one stress, `w0`, held at its value at `t0`. -/
noncomputable def withHeld (D : StressData ι) (s : ι → ℝ) (τ : ℝ → ℝ) (w0 t0 w t : ℝ) : ℝ := open Classical in if w = w0 then qAt D s w0 * r w0 t0 else withTangents D s τ w t

/-- **Theorem L2** of additive_distributional.rst, next to 0. On `(0, t2]` the same holds with the ends 0 and `t2`, if the highest stress has `q ≤ 0`, and its part is held at its value at `t2`. -/
theorem stress_range_low {D : StressData ι} (hD : D.Legal) (s : ι → ℝ) {τ : ℝ → ℝ} (hτ : ∀ w, 0 < τ w ∧ τ w < 1) (hq : qAt D s 1 ≤ 0) {t2 t : ℝ} (h2 : t2 < 1) (ht0 : 0 < t) (ht2 : t ≤ t2) :
    min (mended D s (withHeld D s τ 1 t2) 0) (mended D s (withHeld D s τ 1 t2) t2) ≤ K D s t := by
  have hw : ∀ w ∈ Finset.univ.image D.w, 0 ≤ w ∧ w ≤ 1 := fun w hw => by obtain ⟨i, -, rfl⟩ := Finset.mem_image.1 hw; exact hD.w_mem i
  refine range_step ht0.le ht2 (fun w hm a b ha hb hab => ?_) fun w hm => ?_
  · unfold withHeld
    split_ifs with h
    · rw [← add_mul, hab, one_mul]
    · refine tangents_concave ?_ (rho_pos (hw w hm) ⟨by linarith, h2⟩) ha hb hab
      have : w < 1 := lt_of_le_of_ne (hw w hm).2 h
      unfold rho; linarith
  · unfold withHeld
    split_ifs with h
    · subst h
      refine mul_le_mul_of_nonpos_left (log_le_log ?_ ?_) hq
      · unfold rho; linarith
      · unfold rho; linarith
    · exact tangents_le (rho_pos (hw w hm) ⟨ht0, by linarith⟩) (rho_pos (hw w hm) (hτ w))

/-- **Theorem L2** of additive_distributional.rst, next to 1. On `[t1, 1)` the same holds with the ends `t1` and 1, if the lowest stress has `q ≤ 0`, and its part is held at its value at `t1`. -/
theorem stress_range_high {D : StressData ι} (hD : D.Legal) (s : ι → ℝ) {τ : ℝ → ℝ} (hτ : ∀ w, 0 < τ w ∧ τ w < 1) (hq : qAt D s 0 ≤ 0) {t1 t : ℝ} (h1 : 0 < t1) (ht1 : t1 ≤ t) (ht : t < 1) :
    min (mended D s (withHeld D s τ 0 t1) t1) (mended D s (withHeld D s τ 0 t1) 1) ≤ K D s t := by
  have hw : ∀ w ∈ Finset.univ.image D.w, 0 ≤ w ∧ w ≤ 1 := fun w hw => by obtain ⟨i, -, rfl⟩ := Finset.mem_image.1 hw; exact hD.w_mem i
  refine range_step ht1 ht.le (fun w hm a b ha hb hab => ?_) fun w hm => ?_
  · unfold withHeld
    split_ifs with h
    · rw [← add_mul, hab, one_mul]
    · refine tangents_concave (rho_pos (hw w hm) ⟨h1, by linarith⟩) ?_ ha hb hab
      have : 0 < w := lt_of_le_of_ne (hw w hm).1 (Ne.symm h)
      unfold rho; linarith
  · unfold withHeld
    split_ifs with h
    · subst h
      refine mul_le_mul_of_nonpos_left (log_le_log ?_ ?_) hq
      · unfold rho; linarith
      · unfold rho; linarith
    · exact tangents_le (rho_pos (hw w hm) ⟨by linarith, ht⟩) (rho_pos (hw w hm) (hτ w))

end Surpyval.StressLine

#print axioms Surpyval.StressLine.stress_ceiling
#print axioms Surpyval.StressLine.stress_ceiling_held
#print axioms Surpyval.StressLine.stress_range
#print axioms Surpyval.StressLine.stress_range_low
#print axioms Surpyval.StressLine.stress_range_high
