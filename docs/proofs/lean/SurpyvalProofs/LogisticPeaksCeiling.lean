import SurpyvalProofs.LogisticPeaksCurves

/-!
# A ceiling on a box

Theorem 4 of `docs/proofs/logistic_peaks.rst`, for a log-likelihood written out (`WholeForm`, `Fair`), which that of the rows is (`ageLik_eq`, `wholeOf_fair`). `|b - b0| ≤ h < b0` and `|a - a0| ≤ k` on the box.
-/

open Real Set Filter Topology

namespace Surpyval.LogisticPeaksCeiling

open LogisticPeaksRows LogisticPeaksOneShape LogisticPeaksCurves

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι]

/-! ## `L(t) = log(1 - e^(-t))` -/

/-- `L'(t)`. -/
noncomputable def gapSlope (t : ℝ) : ℝ := 1 / (exp t - 1)

lemma exp_sub_one_pos {t : ℝ} (ht : 0 < t) : 0 < exp t - 1 := by linarith [add_one_lt_exp ht.ne']

lemma hasDeriv_logGap {t : ℝ} (ht : 0 < t) : HasDerivAt logGap (gapSlope t) t := by
  have h1 : HasDerivAt (fun t : ℝ => 1 - exp (-t)) (exp (-t)) t := by simpa using (hasDerivAt_neg t).exp.const_sub 1
  have h0 : 0 < 1 - exp (-t) := by have : exp (-t) < 1 := exp_lt_one_iff.mpr (by linarith); linarith
  refine (h1.log h0.ne').congr_deriv ?_
  have := exp_sub_one_pos ht
  unfold gapSlope
  rw [exp_neg]; have := exp_pos t; field_simp

/-- **`L''(t) = -1 / (4 sinh²(t / 2))`.** -/
lemma hasDeriv_gapSlope {t : ℝ} (ht : 0 < t) : HasDerivAt gapSlope (-(1 / (4 * sinh (t / 2) ^ 2))) t := by
  have h0 := exp_sub_one_pos ht
  have h1 : HasDerivAt (fun t : ℝ => exp t - 1) (exp t) t := (hasDerivAt_exp t).sub_const 1
  refine ((hasDerivAt_const t (1 : ℝ)).div h1 h0.ne').congr_deriv ?_
  have hs : 0 < sinh (t / 2) := sinh_pos_iff.mpr (by linarith)
  have e : exp t = exp (t / 2) * exp (t / 2) := by rw [← exp_add]; ring_nf
  have e2 : exp t - 1 = 2 * exp (t / 2) * sinh (t / 2) := by
    rw [sinh_eq, exp_neg, e]; have := exp_pos (t / 2); field_simp
  rw [e2, e]; have := exp_pos (t / 2); field_simp; ring

lemma gapSlope_anti : AntitoneOn gapSlope (Ioi 0) := fun x hx y _ hxy => by
  unfold gapSlope
  exact one_div_le_one_div_of_le (exp_sub_one_pos hx) (by linarith [exp_le_exp.mpr hxy])

/-- A function whose slope does not rise is below its tangents. -/
lemma le_tangent {φ φ' : ℝ → ℝ} {S : Set ℝ} (hS : OrdConnected S) (h : ∀ x ∈ S, HasDerivAt φ (φ' x) x) (ha : AntitoneOn φ' S) {x y : ℝ} (hx : x ∈ S) (hy : y ∈ S) : φ y ≤ φ x + φ' x * (y - x) := by
  rcases lt_trichotomy x y with hlt | rfl | hgt
  · obtain ⟨z, hz, e⟩ := exists_hasDerivAt_eq_slope φ φ' hlt (fun t ht => (h t (hS.out hx hy ht)).continuousAt.continuousWithinAt) fun t ht => h t (hS.out hx hy ⟨ht.1.le, ht.2.le⟩)
    have h1 := ha hx (hS.out hx hy ⟨hz.1.le, hz.2.le⟩) hz.1.le
    rw [eq_div_iff (by linarith)] at e
    nlinarith
  · simp
  · obtain ⟨z, hz, e⟩ := exists_hasDerivAt_eq_slope φ φ' hgt (fun t ht => (h t (hS.out hy hx ht)).continuousAt.continuousWithinAt) fun t ht => h t (hS.out hy hx ⟨ht.1.le, ht.2.le⟩)
    have h1 := ha (hS.out hy hx ⟨hz.1.le, hz.2.le⟩) hx hz.2.le
    rw [eq_div_iff (by linarith)] at e
    nlinarith

lemma logGap_tangent {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : logGap y ≤ logGap x + gapSlope x * (y - x) :=
  le_tangent (S := Ioi 0) ordConnected_Ioi (fun _ ht => hasDeriv_logGap ht) gapSlope_anti hx hy

lemma log_tangent {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : log y ≤ log x + 1 / x * (y - x) := by
  have := log_le_sub_one_of_pos (div_pos hy hx)
  rw [log_div hy.ne' hx.ne'] at this
  have e : 1 / x * (y - x) = y / x - 1 := by field_simp
  linarith

lemma sig_mono' : Monotone sig := monotone_of_deriv_nonneg (fun x => (hasDeriv_sig x).differentiableAt) fun x => by rw [(hasDeriv_sig x).deriv]; exact (bell_pos x).le

lemma soft_tangent (x y : ℝ) : soft x + sig x * (y - x) ≤ soft y := by
  have := le_tangent (φ := fun t => -soft t) (φ' := fun t => -sig t) ordConnected_univ (fun x _ => (hasDeriv_soft' x).neg) (fun x _ y _ h => neg_le_neg (sig_mono' h)) (mem_univ x) (mem_univ y)
  linarith

/-- `L` is concave. -/
lemma logGap_concave : ConcaveOn ℝ (Ioi 0) logGap := by
  refine AntitoneOn.concaveOn_of_deriv (convex_Ioi 0) (fun x hx => (hasDeriv_logGap hx).continuousAt.continuousWithinAt) (fun x hx => (hasDeriv_logGap (interior_subset hx)).differentiableAt.differentiableWithinAt) ?_
  rw [interior_Ioi]
  exact gapSlope_anti.congr fun x hx => (hasDeriv_logGap hx).deriv.symm

/-- `s` is convex. -/
lemma soft_convex : ConvexOn ℝ univ soft := by
  refine MonotoneOn.convexOn_of_deriv convex_univ (fun x _ => (hasDeriv_soft' x).continuousAt.continuousWithinAt) (fun x _ => (hasDeriv_soft' x).differentiableAt.differentiableWithinAt) ?_
  have : deriv soft = sig := funext fun x => (hasDeriv_soft' x).deriv
  rw [this]; exact sig_mono'.monotoneOn _

/-! ## Theorem 4 (a) -/

/-- `c⁺`. -/
noncomputable def up (W : WholeForm ι) (y : ℝ) : ℝ := max (W.c y) 0

/-- `c⁻`. -/
noncomputable def down (W : WholeForm ι) (y : ℝ) : ℝ := max (-W.c y) 0

lemma up_sub_down (W : WholeForm ι) (y : ℝ) : W.c y = up W y - down W y := by
  unfold up down; rcases le_total 0 (W.c y) with h | h
  · rw [max_eq_left h, max_eq_right (by linarith)]; ring
  · rw [max_eq_right h, max_eq_left (by linarith)]; ring

lemma up_nonneg (W : WholeForm ι) (y : ℝ) : 0 ≤ up W y := le_max_right _ _
lemma down_nonneg (W : WholeForm ι) (y : ℝ) : 0 ≤ down W y := le_max_right _ _

/-- `f` of the page. -/
noncomputable def bowl (W : WholeForm ι) (b a : ℝ) : ℝ := W.N * log b + ∑ i, W.m i * logGap (b * W.d i) + W.V * a - b * W.V1 - ∑ y ∈ W.A, up W y * soft (a - b * y)

/-- `g` of the page. -/
noncomputable def rest (W : WholeForm ι) (b a : ℝ) : ℝ := -∑ i, W.w i * logGap (b * W.e i) + ∑ y ∈ W.A, down W y * soft (a - b * y)

lemma val_split (W : WholeForm ι) (b a : ℝ) : W.val b a = bowl W b a + rest W b a := by
  have : ∑ y ∈ W.A, W.c y * soft (a - b * y) = ∑ y ∈ W.A, up W y * soft (a - b * y) - ∑ y ∈ W.A, down W y * soft (a - b * y) := by
    rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun y _ => by rw [up_sub_down W y]; ring
  unfold WholeForm.val bowl rest; rw [this]; ring

/-- The slopes of `f` in `b` and in `a`. -/
noncomputable def bowlB (W : WholeForm ι) (b a : ℝ) : ℝ := W.N / b + ∑ i, W.m i * (W.d i * gapSlope (b * W.d i)) - W.V1 + ∑ y ∈ W.A, up W y * (y * sig (a - b * y))
noncomputable def bowlA (W : WholeForm ι) (b a : ℝ) : ℝ := W.V - ∑ y ∈ W.A, up W y * sig (a - b * y)

/-- The tangent plane of `f` at `(b0, a0)`. -/
noncomputable def plane (W : WholeForm ι) (b0 a0 b a : ℝ) : ℝ := bowl W b0 a0 + bowlB W b0 a0 * (b - b0) + bowlA W b0 a0 * (a - a0)

/-- They are its slopes. -/
lemma hasDeriv_bowl {W : WholeForm ι} (hF : W.Fair) {b : ℝ} (hb : 0 < b) (a : ℝ) : HasDerivAt (fun b => bowl W b a) (bowlB W b a) b ∧ HasDerivAt (fun a => bowl W b a) (bowlA W b a) a := by
  constructor
  · have h1 := (hasDerivAt_log hb.ne').const_mul W.N
    have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => ((hasDeriv_logGap (mul_pos hb (hF.d i))).comp b ((hasDerivAt_id b).mul_const (W.d i))).const_mul (W.m i)
    have h3 := HasDerivAt.fun_sum (u := W.A) fun y _ => ((hasDeriv_soft' (a - b * y)).comp b (((hasDerivAt_id b).mul_const y).const_sub a)).const_mul (up W y)
    refine ((((h1.add h2).add_const (W.V * a)).sub ((hasDerivAt_id b).mul_const W.V1)).sub h3).congr_deriv ?_
    unfold bowlB
    have e1 : ∑ i, W.m i * (gapSlope (b * W.d i) * (1 * W.d i)) = ∑ i, W.m i * (W.d i * gapSlope (b * W.d i)) := Finset.sum_congr rfl fun i _ => by ring
    have e2 : ∑ y ∈ W.A, up W y * (sig (a - b * y) * -(1 * y)) = -∑ y ∈ W.A, up W y * (y * sig (a - b * y)) := by rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun y _ => by ring
    rw [e1, e2]; ring
  · have h3 := HasDerivAt.fun_sum (u := W.A) fun y _ => ((hasDeriv_soft' (a - b * y)).comp a ((hasDerivAt_id a).sub_const (b * y))).const_mul (up W y)
    refine (((((hasDerivAt_id a).const_mul W.V).const_add (W.N * log b + ∑ i, W.m i * logGap (b * W.d i))).sub_const (b * W.V1)).sub h3).congr_deriv ?_
    simp [bowlA]

/-- `f` is below its tangent planes. -/
lemma bowl_le {W : WholeForm ι} (hF : W.Fair) {b b0 : ℝ} (hb : 0 < b) (hb0 : 0 < b0) (a a0 : ℝ) : bowl W b a ≤ plane W b0 a0 b a := by
  have h1 := mul_le_mul_of_nonneg_left (log_tangent hb0 hb) hF.N
  have h2 : ∑ i, W.m i * logGap (b * W.d i) ≤ ∑ i, (W.m i * logGap (b0 * W.d i) + W.m i * (W.d i * gapSlope (b0 * W.d i)) * (b - b0)) := Finset.sum_le_sum fun i _ => by
    have := mul_le_mul_of_nonneg_left (logGap_tangent (mul_pos hb0 (hF.d i)) (mul_pos hb (hF.d i))) (hF.m i)
    refine this.trans (le_of_eq ?_); ring
  have h3 : ∑ y ∈ W.A, (up W y * soft (a0 - b0 * y) + up W y * sig (a0 - b0 * y) * (a - a0) - up W y * (y * sig (a0 - b0 * y)) * (b - b0)) ≤ ∑ y ∈ W.A, up W y * soft (a - b * y) := Finset.sum_le_sum fun y _ => by
    have := mul_le_mul_of_nonneg_left (soft_tangent (a0 - b0 * y) (a - b * y)) (up_nonneg W y)
    refine le_trans (le_of_eq ?_) this; ring
  rw [Finset.sum_add_distrib, ← Finset.sum_mul] at h2
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul] at h3
  unfold plane bowlB bowlA bowl
  have e : W.N * (log b0 + 1 / b0 * (b - b0)) = W.N * log b0 + W.N / b0 * (b - b0) := by ring
  rw [e] at h1
  linarith

lemma convex_gap {e : ℝ} (he : 0 < e) : ConvexOn ℝ (Ioi 0) fun b => -logGap (b * e) := by
  refine ⟨convex_Ioi 0, fun x hx y hy s t hs ht hst => ?_⟩
  have h1 : s * logGap (x * e) + t * logGap (y * e) ≤ logGap (s * (x * e) + t * (y * e)) := logGap_concave.2 (mul_pos hx he) (mul_pos hy he) hs ht hst
  have h2 : s * (x * e) + t * (y * e) = (s * x + t * y) * e := by ring
  rw [h2] at h1
  change -logGap ((s * x + t * y) * e) ≤ s * -logGap (x * e) + t * -logGap (y * e)
  linarith

/-- `s` of a line is convex. -/
lemma convex_soft (u v : ℝ) (S : Set ℝ) (hS : Convex ℝ S) : ConvexOn ℝ S fun x => soft (u + v * x) := by
  refine ⟨hS, fun x _ y _ s t hs ht hst => ?_⟩
  have h1 : soft (s * (u + v * x) + t * (u + v * y)) ≤ s * soft (u + v * x) + t * soft (u + v * y) := soft_convex.2 (mem_univ _) (mem_univ _) hs ht hst
  have h2 : s * (u + v * x) + t * (u + v * y) = u + v * (s * x + t * y) := by linear_combination u * hst
  rw [h2] at h1
  exact h1

lemma convex_sum {κ : Type*} {S : Set ℝ} (hS : Convex ℝ S) (A : Finset κ) {f : κ → ℝ → ℝ} (h : ∀ i, ConvexOn ℝ S (f i)) : ConvexOn ℝ S fun x => ∑ i ∈ A, f i x := by
  classical
  induction A using Finset.induction_on with
  | empty => simpa using convexOn_const (0 : ℝ) hS
  | insert i A hi ih => simp only [Finset.sum_insert hi]; exact (h i).add ih

/-- `g` is convex in `b` and in `a`. -/
lemma rest_convex_b {W : WholeForm ι} (hF : W.Fair) (a : ℝ) : ConvexOn ℝ (Ioi 0) fun b => rest W b a := by
  have h1 : ∀ i, ConvexOn ℝ (Ioi 0) fun b => W.w i * -logGap (b * W.e i) := fun i => (convex_gap (hF.e i)).smul (hF.w i)
  have h2 : ∀ y, ConvexOn ℝ (Ioi 0) fun b => down W y * soft (a - b * y) := fun y => by
    have h := (convex_soft a (-y) _ (convex_Ioi 0)).smul (down_nonneg W y)
    refine h.congr fun b _ => ?_
    change down W y * soft (a + -y * b) = _
    rw [show a + -y * b = a - b * y by ring]
  have e : (fun b => rest W b a) = fun b => ∑ i, W.w i * -logGap (b * W.e i) + ∑ y ∈ W.A, down W y * soft (a - b * y) := by
    funext b; unfold rest; rw [← Finset.sum_neg_distrib]; congr 1; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]
  have s1 := convex_sum (convex_Ioi 0) Finset.univ h1
  have s2 := convex_sum (convex_Ioi 0) W.A h2
  exact s1.add s2

lemma rest_convex_a (W : WholeForm ι) (b : ℝ) : ConvexOn ℝ univ fun a => rest W b a := by
  have h2 : ∀ y, ConvexOn ℝ univ fun a => down W y * soft (a - b * y) := fun y => by
    have h := (convex_soft (-(b * y)) 1 _ convex_univ).smul (down_nonneg W y)
    refine h.congr fun a _ => ?_
    change down W y * soft (-(b * y) + 1 * a) = _
    rw [show -(b * y) + 1 * a = a - b * y by ring]
  have s2 := convex_sum convex_univ W.A h2
  unfold rest
  exact (convexOn_const _ convex_univ).add s2

/-- A convex function with a linear one added is, between two points, at most as high as at one of them. -/
lemma convex_end {φ : ℝ → ℝ} {S : Set ℝ} (h : ConvexOn ℝ S φ) (u v : ℝ) {x y z : ℝ} (hx : x ∈ S) (hy : y ∈ S) (hz : z ∈ Icc x y) :
    u + v * z + φ z ≤ u + v * x + φ x ∨ u + v * z + φ z ≤ u + v * y + φ y := by
  have hl : ConvexOn ℝ S fun t => u + v * t + φ t := by
    refine ConvexOn.add ⟨h.1, fun p _ q _ s t _ _ hst => le_of_eq ?_⟩ h
    simp only [smul_eq_mul]; linear_combination (-u) * hst
  exact le_max_iff.mp (hl.le_max_of_mem_Icc hx hy hz)

/-- **Theorem 4 (a)** of logistic_peaks.rst. On the box the log-likelihood is at most the highest value, at one of its four corners, of the tangent plane of `f` at the middle plus `g`. -/
theorem logisticPeaks_corner {W : WholeForm ι} (hF : W.Fair) {b0 a0 h k b a : ℝ} (hh : h < b0) (hb : |b - b0| ≤ h) (ha : |a - a0| ≤ k) :
    ∃ b' ∈ ({b0 - h, b0 + h} : Set ℝ), ∃ a' ∈ ({a0 - k, a0 + k} : Set ℝ), W.val b a ≤ plane W b0 a0 b' a' + rest W b' a' := by
  have hh0 : 0 ≤ h := (abs_nonneg _).trans hb
  rw [abs_le] at hb ha
  have hb1 : 0 < b := by linarith
  have h1 : W.val b a ≤ plane W b0 a0 b a + rest W b a := by rw [val_split]; linarith [bowl_le hF hb1 (by linarith : 0 < b0) a a0]
  -- first along `b`, then along `a`
  have h2 : ∃ b' ∈ ({b0 - h, b0 + h} : Set ℝ), plane W b0 a0 b a + rest W b a ≤ plane W b0 a0 b' a + rest W b' a := by
    have := convex_end (rest_convex_b hF a) (bowl W b0 a0 - bowlB W b0 a0 * b0 + bowlA W b0 a0 * (a - a0)) (bowlB W b0 a0) (x := b0 - h) (y := b0 + h) (z := b) (show 0 < b0 - h by linarith) (show 0 < b0 + h by linarith) ⟨by linarith, by linarith⟩
    rcases this with hc | hc
    · exact ⟨b0 - h, by simp, by unfold plane; linarith⟩
    · exact ⟨b0 + h, by simp, by unfold plane; linarith⟩
  obtain ⟨b', hb', h2⟩ := h2
  have := convex_end (rest_convex_a W b') (bowl W b0 a0 + bowlB W b0 a0 * (b' - b0) - bowlA W b0 a0 * a0) (bowlA W b0 a0) (x := a0 - k) (y := a0 + k) (z := a) trivial trivial ⟨by linarith, by linarith⟩
  rcases this with hc | hc
  · exact ⟨b', hb', a0 - k, by simp, h1.trans (h2.trans (by unfold plane; linarith))⟩
  · exact ⟨b', hb', a0 + k, by simp, h1.trans (h2.trans (by unfold plane; linarith))⟩

end Surpyval.LogisticPeaksCeiling

#print axioms Surpyval.LogisticPeaksCeiling.logisticPeaks_corner
