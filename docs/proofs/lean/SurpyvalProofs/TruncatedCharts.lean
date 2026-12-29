import SurpyvalProofs.TruncatedBox
import SurpyvalProofs.TruncatedLimitsRight
import SurpyvalProofs.TruncatedTilt

/-!
# The charts

For **Theorem 12** of `docs/proofs/truncated.rst`, "The charts". In each the density of the age is `exp ψ` but for a factor that is the same for every age (`logistic_tail`, `largest_tail`, `smallest_tail`, `normal_tail`, `next_to_ages`), so a row is
`rowRange` or `rowKnown` of `TruncatedBox.lean` (`chart_range`, `chart_known`), and the ceiling of a box is that of `range_ceiling` and `known_ceiling`. The first and the second derivative of `ψ` along a step, the page's `f` and `X`, are written out:
`*_step` says that what Taylor's theorem leaves is between any bounds of `X`. `three_charts`: the charts cover the members up to `a = A`.
-/

open Real Set MeasureTheory Filter Topology

namespace Surpyval.TruncatedCharts

open TruncatedDefinitions TruncatedBox TruncatedTilt

variable {L : Law}

/-- The chance of a stretch with a start is the integral of the density. -/
lemma chance_integral {a b : ℝ} (ha : 0 < a) (p : ℝ) {q : EReal} (hpq : (p : EReal) < q) : IntegrableOn (L.dens a b) (stretch p q) ∧ ∫ y in stretch p q, L.dens a b y = L.chance a b p q := by
  have d : ∀ y, HasDerivAt (fun y => L.F (a * y + b)) (L.dens a b y) y := fun y => by
    have k : HasDerivAt (fun y : ℝ => a * y + b) a y := by simpa using ((hasDerivAt_id y).const_mul a).add_const b
    exact ((L.deriv (a * y + b)).comp y k).congr_deriv (by unfold Law.dens; ring)
  have c : Continuous (L.dens a b) := by unfold Law.dens; exact continuous_const.mul (L.cont.comp (by fun_prop))
  induction q with
  | bot => exact absurd hpq not_lt_bot
  | top =>
    have e : stretch p ⊤ = Ioi p := by ext y; simp [stretch]
    have t : Tendsto (fun y => L.F (a * y + b)) atTop (𝓝 1) := L.high.comp (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop ha))
    rw [e]
    exact ⟨integrableOn_Ioi_deriv_of_nonneg' (fun y _ => d y) (fun y _ => (L.dens_pos ha b y).le) t, integral_Ioi_of_hasDerivAt_of_nonneg' (fun y _ => d y) (fun y _ => (L.dens_pos ha b y).le) t⟩
  | coe q =>
    have h := EReal.coe_lt_coe_iff.mp hpq
    have e : stretch p q = Ioo p q := by ext y; simp [stretch]
    rw [e]
    refine ⟨(c.continuousOn.integrableOn_compact isCompact_Icc).mono_set Ioo_subset_Icc_self, ?_⟩
    rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le h.le]
    exact intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => d y) (c.intervalIntegrable _ _)

/-- `ψ` is the log of the density, but for a factor `C`. -/
def InChart (L : Law) (a b C : ℝ) (ψ : ℝ → ℝ) : Prop := 0 < C ∧ ∀ y, L.dens a b y = C * exp (ψ y)

variable {a b C : ℝ} {ψ : ℝ → ℝ}

lemma chart_mass (h : InChart L a b C ψ) (ha : 0 < a) (p : ℝ) {q : EReal} (hpq : (p : EReal) < q) : IntegrableOn (fun y => exp (ψ y)) (stretch p q) ∧ L.chance a b p q = C * mass (stretch p q) ψ ∧ 0 < mass (stretch p q) ψ := by
  obtain ⟨i, e⟩ := chance_integral (L := L) (b := b) ha p hpq
  have f : ∀ y, exp (ψ y) = C⁻¹ * L.dens a b y := fun y => by rw [h.2]; have := h.1.ne'; field_simp
  have k : L.chance a b p q = C * mass (stretch p q) ψ := by unfold mass; rw [← integral_const_mul, ← e]; exact integral_congr_ae (Eventually.of_forall fun y => h.2 y)
  refine ⟨(i.const_mul C⁻¹).congr (Eventually.of_forall fun y => (f y).symm), k, ?_⟩
  have := L.chance_pos ha b hpq
  rw [k] at this; exact pos_of_mul_pos_right this h.1.le

/-- **What a range adds**, from its `ψ`. -/
theorem chart_range (h : InChart L a b C ψ) (ha : 0 < a) {l p n : ℝ} {q r : EReal} (hpq : (p : EReal) < q) (hlr : (l : EReal) < r) : L.add a b ⟨.within p q, l, r, n⟩ = n * rowRange (stretch p q) (stretch l r) ψ := by
  obtain ⟨-, e1, p1⟩ := chart_mass h ha p hpq
  obtain ⟨-, e2, p2⟩ := chart_mass h ha l hlr
  simp only [Law.add, Law.seen, rowRange]
  rw [e1, e2, log_mul h.1.ne' p1.ne', log_mul h.1.ne' p2.ne']; ring

/-- **What an exact failure adds.** -/
theorem chart_known (h : InChart L a b C ψ) (ha : 0 < a) {l y n : ℝ} {r : EReal} (hlr : (l : EReal) < r) : L.add a b ⟨.at y, l, r, n⟩ = n * rowKnown y (stretch l r) ψ := by
  obtain ⟨-, e2, p2⟩ := chart_mass h ha l hlr
  simp only [Law.add, Law.seen, rowKnown]
  rw [e2, h.2, log_mul h.1.ne' (exp_pos _).ne', log_mul h.1.ne' p2.ne', log_exp]; ring

/-! ## The density in each chart -/

/-- Chart 1: next to the ages, in `(a, s)` with `s = a c + b`. -/
lemma next_to_ages (L : Law) {a : ℝ} (ha : 0 < a) (c s : ℝ) : InChart L a (s - a * c) a fun y => log (L.f (a * (y - c) + s)) :=
  ⟨ha, fun y => by unfold Law.dens; rw [exp_log (L.pos _)]; congr 2; ring⟩

/-- Chart 2, the logistic law, in `(a, e)` with `e = exp (-b)`. -/
lemma logistic_tail {a e : ℝ} (ha : 0 < a) (he : 0 < e) : InChart logistic a (-log e) (a * e) fun y => -(a * y) - 2 * log (1 + e * exp (-(a * y))) := by
  refine ⟨by positivity, fun y => ?_⟩
  have p : 0 < 1 + e * exp (-(a * y)) := by positivity
  have q : exp (-(a * y + -log e)) = e * exp (-(a * y)) := by rw [neg_add, neg_neg, exp_add, exp_log he]; ring
  simp only [Law.dens, logistic]
  rw [q, exp_sub, show 2 * log (1 + e * exp (-(a * y))) = log ((1 + e * exp (-(a * y))) ^ 2) by rw [log_pow]; norm_num, exp_log (by positivity)]
  ring

/-- The largest value's law. -/
lemma largest_tail {a e : ℝ} (ha : 0 < a) (he : 0 < e) : InChart largest a (-log e) (a * e) fun y => -(a * y) - e * exp (-(a * y)) := by
  refine ⟨by positivity, fun y => ?_⟩
  have q : exp (-(a * y + -log e)) = e * exp (-(a * y)) := by rw [neg_add, neg_neg, exp_add, exp_log he]; ring
  simp only [Law.dens, largest]
  rw [q, sub_eq_add_neg, exp_add]; ring

/-- The smallest value's law, in `(h, a)` with `h = a exp b`. -/
lemma smallest_tail {h a : ℝ} (hh : 0 < h) (ha : 0 < a) : InChart smallest a (log (h / a)) (h * exp (-(h / a))) fun y => a * y - h * ((exp (a * y) - 1) / a) := by
  refine ⟨by positivity, fun y => ?_⟩
  simp only [Law.dens, smallest]
  rw [exp_add, exp_log (by positivity), mul_assoc h, ← exp_add, show a * (exp (a * y) * (h / a) * exp (-(exp (a * y) * (h / a)))) = h * (exp (a * y) * exp (-(exp (a * y) * (h / a)))) by field_simp, ← exp_add]
  congr 2; field_simp; ring

/-- The normal law, in `(h, k) = (a b, a²)`. -/
lemma normal_tail (h : ℝ) {k : ℝ} (hk : 0 < k) : InChart normal √k (h / √k) (√k * (normal.f 0 * exp (-(h ^ 2 / (2 * k))))) fun y => -(h * y) - k * y ^ 2 / 2 := by
  have r := sqrt_pos.mpr hk
  have f0 := normal.pos 0
  refine ⟨by positivity, fun y => ?_⟩
  have e : normal.f (√k * y + h / √k) = normal.f 0 * exp (-(√k * y + h / √k) ^ 2 / 2) := by
    simp only [normal, bell]; rw [div_mul_eq_mul_div]; congr 1; simp
  simp only [Law.dens]
  rw [e, mul_assoc √k, mul_assoc (normal.f 0), ← exp_add]
  congr 3
  have s := sq_sqrt hk.le
  field_simp
  rw [s]; ring

/-- **The charts cover the members** up to `a = A`: next to the ages; `b ≥ Z`, all ages from 0 to 1 above the mode by `Z` or more; `a + b ≤ -Z`, the mirror image. -/
theorem three_charts (Z a b : ℝ) : (b ≤ Z ∧ -Z ≤ a + b) ∨ Z ≤ b ∨ a + b ≤ -Z := by
  by_cases h1 : Z ≤ b
  · exact .inr (.inl h1)
  by_cases h2 : a + b ≤ -Z
  · exact .inr (.inr h2)
  · exact .inl ⟨(not_le.mp h1).le, (not_le.mp h2).le⟩

/-! ## The first and second derivatives along a step -/

section steps
variable {lo hi : ℝ}

lemma moves (x d s : ℝ) : HasDerivAt (fun s : ℝ => x + s * d) d s := by simpa using ((hasDerivAt_id s).mul_const d).const_add x

/-- Chart 1: `f = h' dz` and `X = h'' dz²`, `dz` the step of the place. -/
theorem ages_step {h h' h'' : ℝ → ℝ} (h1 : ∀ z, HasDerivAt h (h' z) z) (h2 : ∀ z, HasDerivAt h' (h'' z) z) (z dz : ℝ) (hX : ∀ s ∈ Icc (0 : ℝ) 1, h'' (z + s * dz) * dz ^ 2 ∈ Icc lo hi) :
    2 * (h (z + dz) - h z - h' z * dz) ∈ Icc lo hi := by
  have := taylor_rest (g := fun s => h (z + s * dz)) (g' := fun s => h' (z + s * dz) * dz) (g'' := fun s => h'' (z + s * dz) * dz ^ 2)
    (fun s _ => (h1 _).comp s (moves z dz s)) (fun s _ => (((h2 _).comp s (moves z dz s)).mul_const dz).congr_deriv (by ring)) hX
  simpa using this

/-- `x = e exp (-a y)` along a step, and its two derivatives. -/
noncomputable def xOf (a e da de y s : ℝ) : ℝ := (e + s * de) * exp (-((a + s * da) * y))
noncomputable def xOf₁ (a e da de y s : ℝ) : ℝ := (de - (e + s * de) * (y * da)) * exp (-((a + s * da) * y))
noncomputable def xOf₂ (a e da de y s : ℝ) : ℝ := ((e + s * de) * (y * da) ^ 2 - 2 * (y * da) * de) * exp (-((a + s * da) * y))

lemma x_one (a e da de y s : ℝ) : HasDerivAt (xOf a e da de y) (xOf₁ a e da de y s) s := by
  have k : HasDerivAt (fun s => exp (-((a + s * da) * y))) (exp (-((a + s * da) * y)) * -(da * y)) s := ((moves a da s).mul_const y).neg.exp
  exact ((moves e de s).mul k).congr_deriv (by unfold xOf₁; ring)

lemma x_two (a e da de y s : ℝ) : HasDerivAt (xOf₁ a e da de y) (xOf₂ a e da de y s) s := by
  have k : HasDerivAt (fun s => exp (-((a + s * da) * y))) (exp (-((a + s * da) * y)) * -(da * y)) s := ((moves a da s).mul_const y).neg.exp
  exact ((((moves e de s).mul_const (y * da)).const_sub de).mul k).congr_deriv (by unfold xOf₂; ring)

/-- Chart 2, the largest value's law: `f = -y da - x'`, `X = -x''`. -/
theorem largest_step (a e da de y : ℝ) (hX : ∀ s ∈ Icc (0 : ℝ) 1, -xOf₂ a e da de y s ∈ Icc lo hi) :
    2 * ((-((a + da) * y) - (e + de) * exp (-((a + da) * y))) - (-(a * y) - e * exp (-(a * y))) - (-(da * y) - xOf₁ a e da de y 0)) ∈ Icc lo hi := by
  have := taylor_rest (g := fun s => -((a + s * da) * y) - xOf a e da de y s) (g' := fun s => -(da * y) - xOf₁ a e da de y s) (g'' := fun s => -xOf₂ a e da de y s)
    (fun s _ => ((moves a da s).mul_const y).neg.sub (x_one a e da de y s)) (fun s _ => (x_two a e da de y s).const_sub _) hX
  simpa [xOf] using this

/-- The logistic law: `f = -y da - 2 x' / (1 + x)`, `X = 2 x'² / (1 + x)² - 2 x'' / (1 + x)`. -/
theorem logistic_step {a e da de y : ℝ} (h0 : 0 ≤ e) (h1 : 0 ≤ e + de)
    (hX : ∀ s ∈ Icc (0 : ℝ) 1, 2 * xOf₁ a e da de y s ^ 2 / (1 + xOf a e da de y s) ^ 2 - 2 * xOf₂ a e da de y s / (1 + xOf a e da de y s) ∈ Icc lo hi) :
    2 * ((-((a + da) * y) - 2 * log (1 + (e + de) * exp (-((a + da) * y)))) - (-(a * y) - 2 * log (1 + e * exp (-(a * y)))) - (-(da * y) - 2 * xOf₁ a e da de y 0 / (1 + e * exp (-(a * y))))) ∈ Icc lo hi := by
  have p : ∀ s ∈ Icc (0 : ℝ) 1, 0 < 1 + xOf a e da de y s := fun s hs => by
    have : 0 ≤ e + s * de := by nlinarith [hs.1, hs.2]
    unfold xOf; positivity
  have := taylor_rest (g := fun s => -((a + s * da) * y) - 2 * log (1 + xOf a e da de y s)) (g' := fun s => -(da * y) - 2 * (xOf₁ a e da de y s / (1 + xOf a e da de y s)))
    (g'' := fun s => 2 * xOf₁ a e da de y s ^ 2 / (1 + xOf a e da de y s) ^ 2 - 2 * xOf₂ a e da de y s / (1 + xOf a e da de y s))
    (fun s hs => ((moves a da s).mul_const y).neg.sub ((((x_one a e da de y s).const_add 1).log (p s hs).ne').const_mul 2))
    (fun s hs => (((((x_two a e da de y s).div ((x_one a e da de y s).const_add 1) (p s hs).ne').const_mul 2).const_sub _)).congr_deriv (by have := (p s hs).ne'; field_simp; ring)) hX
  simpa [xOf, mul_div_assoc] using this

/-- `(exp (a y) - 1) / a` and its two derivatives in `a`. -/
noncomputable def grow (y a : ℝ) : ℝ := (exp (a * y) - 1) / a
noncomputable def grow₁ (y a : ℝ) : ℝ := (a * y * exp (a * y) - (exp (a * y) - 1)) / a ^ 2
noncomputable def grow₂ (y a : ℝ) : ℝ := ((a * y) ^ 2 * exp (a * y) - 2 * (a * y * exp (a * y) - (exp (a * y) - 1))) / a ^ 3

lemma grow_one (y : ℝ) {a : ℝ} (ha : a ≠ 0) : HasDerivAt (grow y) (grow₁ y a) a := by
  have k : HasDerivAt (fun a => exp (a * y)) (exp (a * y) * y) a := by simpa using ((hasDerivAt_id a).mul_const y).exp
  exact ((k.sub_const 1).div (hasDerivAt_id a) ha).congr_deriv (by unfold grow₁; simp only [id]; ring)

lemma grow_two (y : ℝ) {a : ℝ} (ha : a ≠ 0) : HasDerivAt (grow₁ y) (grow₂ y a) a := by
  have k : HasDerivAt (fun a => exp (a * y)) (exp (a * y) * y) a := by simpa using ((hasDerivAt_id a).mul_const y).exp
  have m : HasDerivAt (fun a : ℝ => a * y) y a := by simpa using (hasDerivAt_id a).mul_const y
  refine (((m.mul k).sub (k.sub_const 1)).div (hasDerivAt_pow 2 a) (pow_ne_zero 2 ha)).congr_deriv ?_
  unfold grow₂; simp only [Pi.sub_apply, Pi.mul_apply]; push_cast; field_simp; ring

/-- The smallest value's law: `f = y da - g dh - h g' da`, `X = -2 g' da dh - h g'' da²`, `g = grow`. -/
theorem smallest_step {h a dh da y : ℝ} (h0 : 0 < a) (h1 : 0 < a + da) (hX : ∀ s ∈ Icc (0 : ℝ) 1, -(2 * grow₁ y (a + s * da) * da * dh) - (h + s * dh) * grow₂ y (a + s * da) * da ^ 2 ∈ Icc lo hi) :
    2 * (((a + da) * y - (h + dh) * grow y (a + da)) - (a * y - h * grow y a) - (da * y - (dh * grow y a + h * (grow₁ y a * da)))) ∈ Icc lo hi := by
  have p : ∀ s ∈ Icc (0 : ℝ) 1, a + s * da ≠ 0 := fun s hs => by
    have : 0 < a + s * da := by
      rcases le_or_gt 0 da with h | h
      · have := mul_nonneg hs.1 h; linarith
      · nlinarith [hs.2]
    exact this.ne'
  have g1 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => grow y (a + s * da)) (grow₁ y (a + s * da) * da) s := fun s hs => HasDerivAt.comp (h₂ := grow y) (h := fun s => a + s * da) s (grow_one y (p s hs)) (moves a da s)
  have g2 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => grow₁ y (a + s * da)) (grow₂ y (a + s * da) * da) s := fun s hs => HasDerivAt.comp (h₂ := grow₁ y) (h := fun s => a + s * da) s (grow_two y (p s hs)) (moves a da s)
  have d1 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => (a + s * da) * y - (h + s * dh) * grow y (a + s * da)) (da * y - (dh * grow y (a + s * da) + (h + s * dh) * (grow₁ y (a + s * da) * da))) s := fun s hs =>
    ((moves a da s).mul_const y).fun_sub ((moves h dh s).fun_mul (g1 s hs))
  have d2 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => da * y - (dh * grow y (a + s * da) + (h + s * dh) * (grow₁ y (a + s * da) * da))) (-(2 * grow₁ y (a + s * da) * da * dh) - (h + s * dh) * grow₂ y (a + s * da) * da ^ 2) s := fun s hs =>
    ((((g1 s hs).const_mul dh).fun_add ((moves h dh s).fun_mul ((g2 s hs).mul_const da))).const_sub _).congr_deriv (by ring)
  have := taylor_rest d1 d2 hX
  simp only [zero_mul, add_zero, one_mul] at this
  exact this

/-- The normal law: `f = -(y dh + y² dk / 2)`, and `X = 0`. -/
theorem normal_step (h k dh dk y : ℝ) : (-((h + dh) * y) - (k + dk) * y ^ 2 / 2) - (-(h * y) - k * y ^ 2 / 2) - (-(y * dh + y ^ 2 / 2 * dk)) = 0 := by ring

end steps

end Surpyval.TruncatedCharts

#print axioms Surpyval.TruncatedCharts.chart_range
#print axioms Surpyval.TruncatedCharts.chart_known
#print axioms Surpyval.TruncatedCharts.logistic_tail
#print axioms Surpyval.TruncatedCharts.largest_tail
#print axioms Surpyval.TruncatedCharts.smallest_tail
#print axioms Surpyval.TruncatedCharts.normal_tail
#print axioms Surpyval.TruncatedCharts.three_charts
#print axioms Surpyval.TruncatedCharts.logistic_step
#print axioms Surpyval.TruncatedCharts.smallest_step
