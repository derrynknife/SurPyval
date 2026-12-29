import Mathlib

/-!
# The variance of a law with a log-concave density falls when the law is cut

Lemma 3 of `docs/proofs/growth.rst`. The density is a function `f` on the whole line, 0 outside the interval `J` of the page: `Bow f` says that it is log-concave there, `f = e^φ` with `φ` concave on `J`, and that the square of the time has a mean. What is used of it is `f t * f y ≤ f x * f (t + y - x)` for `t ≤ x ≤ y` (`Four`). `F`, `G`, `H` of the page are `F0`, `F1`, `F2`, and the variance below `c` is `2 H / F - (G / F)²`.
-/

open Real Set Filter Topology MeasureTheory
open scoped Pointwise

namespace Surpyval.GrowthCut

/-- The four points of a log-concave function. -/
def Four (b : ℝ → ℝ) : Prop := ∀ t x y, t ≤ x → x ≤ y → b t * b y ≤ b x * b (t + y - x)

/-- `e` to a concave function on an interval, 0 outside. -/
lemma four_of_concave {J : Set ℝ} {φ : ℝ → ℝ} (h : ConcaveOn ℝ J φ) : Four (J.indicator fun x => exp (φ x)) := by
  intro t x y htx hxy
  by_cases ht : t ∈ J
  · by_cases hy : y ∈ J
    · have oc := h.1.ordConnected
      have hx : x ∈ J := oc.out ht hy ⟨htx, hxy⟩
      have hx' : t + y - x ∈ J := oc.out ht hy ⟨by linarith, by linarith⟩
      rw [indicator_of_mem ht, indicator_of_mem hy, indicator_of_mem hx, indicator_of_mem hx', ← exp_add, ← exp_add, exp_le_exp]
      rcases (htx.trans hxy).eq_or_lt with e | lt
      · have e1 : x = t := by linarith
        subst e1; subst e; simp
      · have d : 0 < y - t := by linarith
        have e3 : (y - x) / (y - t) + (x - t) / (y - t) = 1 := by field_simp; ring
        have p1 : 0 ≤ (y - x) / (y - t) := div_nonneg (by linarith) d.le
        have p2 : 0 ≤ (x - t) / (y - t) := div_nonneg (by linarith) d.le
        have a1 := h.2 ht hy p1 p2 e3
        have a2 := h.2 ht hy p2 p1 (by rw [add_comm]; exact e3)
        have e1 : (y - x) / (y - t) * t + (x - t) / (y - t) * y = x := by field_simp; ring
        have e2 : (x - t) / (y - t) * t + (y - x) / (y - t) * y = t + y - x := by field_simp; ring
        simp only [smul_eq_mul] at a1 a2
        rw [e1] at a1; rw [e2] at a2
        have e4 : (y - x) / (y - t) * φ t + (x - t) / (y - t) * φ y + ((x - t) / (y - t) * φ t + (y - x) / (y - t) * φ y) = ((y - x) / (y - t) + (x - t) / (y - t)) * (φ t + φ y) := by ring
        rw [e3, one_mul] at e4
        linarith
    · rw [indicator_of_notMem hy, mul_zero]
      exact mul_nonneg (indicator_nonneg (fun _ _ => (exp_pos _).le) _) (indicator_nonneg (fun _ _ => (exp_pos _).le) _)
  · rw [indicator_of_notMem ht, zero_mul]
    exact mul_nonneg (indicator_nonneg (fun _ _ => (exp_pos _).le) _) (indicator_nonneg (fun _ _ => (exp_pos _).le) _)

/-- A log-concave density, not scaled to 1, with a variance. -/
structure Bow (f : ℝ → ℝ) : Prop where
  shape : ∃ (J : Set ℝ) (φ : ℝ → ℝ), ConcaveOn ℝ J φ ∧ f = J.indicator fun x => exp (φ x)
  i0 : Integrable f
  i1 : Integrable fun x => x * f x
  i2 : Integrable fun x => x ^ 2 * f x

lemma Bow.nonneg {f : ℝ → ℝ} (h : Bow f) (x : ℝ) : 0 ≤ f x := by
  obtain ⟨J, φ, -, rfl⟩ := h.shape
  exact indicator_nonneg (fun _ _ => (exp_pos _).le) _

lemma Bow.four {f : ℝ → ℝ} (h : Bow f) : Four f := by
  obtain ⟨J, φ, hc, rfl⟩ := h.shape
  exact four_of_concave hc

/-! ## The integral of a log-concave function is one -/

section Integral

variable {b B : ℝ → ℝ} (nn : ∀ x, 0 ≤ b x) (four : Four b) (hi : ∀ c, IntegrableOn b (Iic c)) (hB : ∀ c, B c = ∫ x in Iic c, b x)

include nn four hi hB

omit nn in
/-- The rate `b / B` does not rise. -/
lemma falling_rate {t u e : ℝ} (he : 0 ≤ e) (h : t ≤ u - e) : b u * B t ≤ b (u - e) * B (t + e) := by
  have shift : ∫ x in Iic (t + e), b x = ∫ x in Iic t, b (x + e) := by
    have := (measurePreserving_add_right volume e).setIntegral_preimage_emb (MeasurableEquiv.addRight e).measurableEmbedding b (Iic (t + e))
    rw [← this]; congr 1; congr 1; ext x; simp
  have int : IntegrableOn (fun x => b (x + e)) (Iic t) := by
    have := ((measurePreserving_add_right volume e).integrableOn_comp_preimage (MeasurableEquiv.addRight e).measurableEmbedding (f := b) (s := Iic (t + e))).2 (hi _)
    refine this.congr_set_ae (Eventually.of_forall fun x => ?_) |> fun h => h
    simp [Iic]
  rw [hB, hB, shift, ← integral_const_mul, ← integral_const_mul]
  refine setIntegral_mono_on ((hi t).const_mul _) (int.const_mul _) measurableSet_Iic fun x hx => ?_
  have hx : x ≤ t := hx
  have := four x (u - e) u (by linarith) (by linarith)
  rw [show x + u - (u - e) = x + e by ring] at this
  linarith

lemma four_integral : Four B := by
  intro t x y htx hxy
  have B0 : ∀ c, 0 ≤ B c := fun c => by rw [hB]; exact integral_nonneg fun x => nn x
  have d : ∀ {p q}, p ≤ q → B q - B p = ∫ u in p..q, b u := fun {p q} _ => by
    rw [hB, hB]; exact intervalIntegral.integral_Iic_sub_Iic (hi p) (hi q)
  have ii : ∀ p q, IntervalIntegrable b volume p q := fun p q => ⟨(hi q).mono_set fun x hx => hx.2, (hi p).mono_set fun x hx => hx.2⟩
  have e1 : B (t + y - x) - B t = ∫ u in x..y, b (u - (x - t)) := by
    rw [d (by linarith), intervalIntegral.integral_comp_sub_right]; congr 1 <;> ring
  have i2 : IntervalIntegrable (fun u => b (u - (x - t))) volume x y := by
    have := (ii t (t + y - x)).comp_sub_right (x - t)
    rwa [show t + (x - t) = x by ring, show t + y - x + (x - t) = y by ring] at this
  have key : B t * (B y - B x) ≤ B x * (B (t + y - x) - B t) := by
    rw [d hxy, e1, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_mono_on hxy ((ii _ _).const_mul _) (i2.const_mul _) fun u hu => ?_
    have := falling_rate four hi hB (t := t) (u := u) (e := x - t) (by linarith) (by linarith [hu.1])
    rw [show t + (x - t) = x by ring] at this
    linarith
  linarith

end Integral

/-! ## The three integrals -/

noncomputable def F0 (f : ℝ → ℝ) (c : ℝ) : ℝ := ∫ x in Iic c, f x
noncomputable def F1 (f : ℝ → ℝ) (c : ℝ) : ℝ := ∫ x in Iic c, (c - x) * f x
noncomputable def F2 (f : ℝ → ℝ) (c : ℝ) : ℝ := ∫ x in Iic c, (c - x) ^ 2 / 2 * f x

variable {f : ℝ → ℝ}

/-- What grows from `p` to `q` by between `(q - p) B p` and `(q - p) B q` has the slope `B`. -/
lemma slope_between {A B : ℝ → ℝ} (h : ∀ p q, p ≤ q → (q - p) * B p ≤ A q - A p ∧ A q - A p ≤ (q - p) * B q) (hB : Continuous B) (c : ℝ) : HasDerivAt A (B c) c := by
  rw [hasDerivAt_iff_tendsto_slope]
  have t1 : Tendsto (fun x => min (B c) (B x)) (𝓝[≠] c) (𝓝 (B c)) := by
    have := (continuous_const (y := B c)).min hB
    have := (this.tendsto c).mono_left (nhdsWithin_le_nhds (s := {c}ᶜ))
    simpa using this
  have t2 : Tendsto (fun x => max (B c) (B x)) (𝓝[≠] c) (𝓝 (B c)) := by
    have := (continuous_const (y := B c)).max hB
    have := (this.tendsto c).mono_left (nhdsWithin_le_nhds (s := {c}ᶜ))
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' t1 t2 ?_ ?_ <;>
  · filter_upwards [self_mem_nhdsWithin] with x hx
    rw [slope_def_field]
    rcases lt_or_gt_of_ne (show x ≠ c from hx) with l | l
    · obtain ⟨h1, h2⟩ := h x c l.le
      have d : x - c < 0 := by linarith
      first
        | (rw [le_div_iff_of_neg d]; nlinarith [min_le_left (B c) (B x), min_le_right (B c) (B x)])
        | (rw [div_le_iff_of_neg d]; nlinarith [le_max_left (B c) (B x), le_max_right (B c) (B x)])
    · obtain ⟨h1, h2⟩ := h c x l.le
      have d : 0 < x - c := by linarith
      first
        | (rw [le_div_iff₀ d]; nlinarith [min_le_left (B c) (B x), min_le_right (B c) (B x)])
        | (rw [div_le_iff₀ d]; nlinarith [le_max_left (B c) (B x), le_max_right (B c) (B x)])

/-- A slope that is not below 0 has an integral up to `c`, if the function comes from 0. -/
lemma integrable_slope {A B : ℝ → ℝ} (d : ∀ x, HasDerivAt A (B x) x) (hB : Continuous B) (nn : ∀ x, 0 ≤ B x) (An : ∀ x, 0 ≤ A x) (c : ℝ) : IntegrableOn B (Iic c) := by
  refine integrableOn_Iic_of_intervalIntegral_norm_bounded (A c) c (fun a : ℝ => (hB.integrableOn_Icc (a := a) (b := c)).mono_set Ioc_subset_Icc_self) tendsto_id ?_
  filter_upwards [eventually_le_atBot c] with a ha
  have e : ∫ x in a..c, ‖B x‖ = A c - A a := by
    rw [← intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => d x) (hB.intervalIntegrable _ _)]
    exact intervalIntegral.integral_congr fun x _ => norm_of_nonneg (nn x)
  show ∫ x in a..c, ‖B x‖ ≤ A c
  rw [e]; linarith [An a]

section Bow

variable (h : Bow f)

include h

lemma Bow.j1 (c : ℝ) : Integrable fun x => (c - x) * f x := ((h.i0.const_mul c).sub h.i1).congr (Eventually.of_forall fun x => by simp only [Pi.sub_apply]; ring)

lemma Bow.j2 (c : ℝ) : Integrable fun x => (c - x) ^ 2 / 2 * f x :=
  (((h.i0.const_mul (c ^ 2 / 2)).sub (h.i1.const_mul c)).add (h.i2.const_mul (1 / 2))).congr (Eventually.of_forall fun x => by simp only [Pi.sub_apply, Pi.add_apply]; ring)

lemma Bow.F0_sub {p q : ℝ} (hpq : p ≤ q) : F0 f q = F0 f p + ∫ x in Ioc p q, f x := by
  rw [F0, F0, ← setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc h.i0.integrableOn h.i0.integrableOn, Iic_union_Ioc_eq_Iic hpq]

lemma Bow.F0_mono : Monotone (F0 f) := fun p q hpq => by rw [h.F0_sub hpq]; exact le_add_of_nonneg_right (integral_nonneg fun x => h.nonneg x)

lemma Bow.F0_nonneg (c : ℝ) : 0 ≤ F0 f c := integral_nonneg fun x => h.nonneg x

lemma Bow.F0_cont : Continuous (F0 f) := by
  have e : F0 f = fun c => F0 f 0 + ∫ x in (0:ℝ)..c, f x := by
    funext c
    have := intervalIntegral.integral_Iic_sub_Iic (h.i0.integrableOn (s := Iic (0:ℝ))) (h.i0.integrableOn (s := Iic c))
    unfold F0; rw [← this]; ring
  rw [e]; exact continuous_const.add (intervalIntegral.continuous_primitive (fun a b => h.i0.intervalIntegrable) 0)

lemma Bow.F1_step {p q : ℝ} (hpq : p ≤ q) : (q - p) * F0 f p ≤ F1 f q - F1 f p ∧ F1 f q - F1 f p ≤ (q - p) * F0 f q := by
  have e : F1 f q - F1 f p = (q - p) * F0 f p + ∫ x in Ioc p q, (q - x) * f x := by
    have a : F1 f q = (∫ x in Iic p, (q - x) * f x) + ∫ x in Ioc p q, (q - x) * f x := by
      rw [F1, ← setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc (h.j1 q).integrableOn (h.j1 q).integrableOn, Iic_union_Ioc_eq_Iic hpq]
    have b : ∫ x in Iic p, (q - x) * f x = (q - p) * F0 f p + F1 f p := by
      rw [F0, F1, ← integral_const_mul, ← integral_add (h.i0.integrableOn.const_mul _) (h.j1 p).integrableOn]
      congr 1; funext x; ring
    rw [a, b]; ring
  have lo : 0 ≤ ∫ x in Ioc p q, (q - x) * f x := setIntegral_nonneg measurableSet_Ioc fun x hx => mul_nonneg (by linarith [hx.2]) (h.nonneg x)
  have hi : ∫ x in Ioc p q, (q - x) * f x ≤ (q - p) * ∫ x in Ioc p q, f x := by
    rw [← integral_const_mul]
    exact setIntegral_mono_on (h.j1 q).integrableOn (h.i0.integrableOn.const_mul _) measurableSet_Ioc fun x hx => mul_le_mul_of_nonneg_right (by linarith [hx.1]) (h.nonneg x)
  rw [e]
  refine ⟨by linarith, ?_⟩
  rw [h.F0_sub hpq]; linarith

lemma Bow.F1_deriv (c : ℝ) : HasDerivAt (F1 f) (F0 f c) c := slope_between (fun _ _ hpq => h.F1_step hpq) h.F0_cont c

lemma Bow.F1_cont : Continuous (F1 f) := continuous_iff_continuousAt.2 fun c => (h.F1_deriv c).continuousAt

lemma Bow.F1_nonneg (c : ℝ) : 0 ≤ F1 f c := setIntegral_nonneg measurableSet_Iic fun x (hx : x ≤ c) => mul_nonneg (by linarith) (h.nonneg x)

lemma Bow.F2_step {p q : ℝ} (hpq : p ≤ q) : (q - p) * F1 f p ≤ F2 f q - F2 f p ∧ F2 f q - F2 f p ≤ (q - p) * F1 f q := by
  have a : F2 f q = (∫ x in Iic p, (q - x) ^ 2 / 2 * f x) + ∫ x in Ioc p q, (q - x) ^ 2 / 2 * f x := by
    rw [F2, ← setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc (h.j2 q).integrableOn (h.j2 q).integrableOn, Iic_union_Ioc_eq_Iic hpq]
  have a1 : F1 f q = (∫ x in Iic p, (q - x) * f x) + ∫ x in Ioc p q, (q - x) * f x := by
    rw [F1, ← setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc (h.j1 q).integrableOn (h.j1 q).integrableOn, Iic_union_Ioc_eq_Iic hpq]
  have lo : 0 ≤ ∫ x in Ioc p q, (q - x) ^ 2 / 2 * f x := setIntegral_nonneg measurableSet_Ioc fun x _ => mul_nonneg (by positivity) (h.nonneg x)
  have hi : ∫ x in Ioc p q, (q - x) ^ 2 / 2 * f x ≤ (q - p) * ∫ x in Ioc p q, (q - x) * f x := by
    rw [← integral_const_mul]
    exact setIntegral_mono_on (h.j2 q).integrableOn ((h.j1 q).integrableOn.const_mul _) measurableSet_Ioc fun x hx => by
      have := mul_nonneg (mul_nonneg (show 0 ≤ q - x by linarith [hx.2]) (show 0 ≤ 2 * (q - p) - (q - x) by linarith [hx.1])) (h.nonneg x)
      nlinarith
  constructor
  · have : (q - p) * F1 f p ≤ (∫ x in Iic p, (q - x) ^ 2 / 2 * f x) - F2 f p := by
      rw [F1, F2, ← integral_const_mul, ← integral_sub (h.j2 q).integrableOn (h.j2 p).integrableOn]
      exact setIntegral_mono_on ((h.j1 p).integrableOn.const_mul _) ((h.j2 q).integrableOn.sub (h.j2 p).integrableOn) measurableSet_Iic fun x _ => by
        have := mul_nonneg (sq_nonneg (q - p)) (h.nonneg x); nlinarith
    rw [a]; linarith
  · have : (∫ x in Iic p, (q - x) ^ 2 / 2 * f x) - F2 f p ≤ (q - p) * ∫ x in Iic p, (q - x) * f x := by
      rw [F2, ← integral_const_mul, ← integral_sub (h.j2 q).integrableOn (h.j2 p).integrableOn]
      exact setIntegral_mono_on ((h.j2 q).integrableOn.sub (h.j2 p).integrableOn) ((h.j1 q).integrableOn.const_mul _) measurableSet_Iic fun x _ => by
        have := mul_nonneg (sq_nonneg (q - p)) (h.nonneg x); nlinarith
    rw [a, a1]; linarith

lemma Bow.F2_deriv (c : ℝ) : HasDerivAt (F2 f) (F1 f c) c := slope_between (fun _ _ hpq => h.F2_step hpq) h.F1_cont c

lemma Bow.F1_far : Tendsto (F1 f) atBot (𝓝 0) := by
  have t : Tendsto (fun c => ∫ x in Iic c, 2 * |x * f x|) atBot (𝓝 0) := tendsto_integral_Iic_zero tendsto_id
  refine squeeze_zero' (Eventually.of_forall h.F1_nonneg) ?_ t
  filter_upwards [eventually_le_atBot (0:ℝ)] with c hc
  refine setIntegral_mono_on (h.j1 c).integrableOn (h.i1.abs.const_mul 2).integrableOn measurableSet_Iic fun x (hx : x ≤ c) => ?_
  rw [abs_mul, abs_of_nonneg (h.nonneg x), abs_of_nonpos (hx.trans hc)]
  have := mul_nonneg (show 0 ≤ -x - c by linarith) (h.nonneg x); nlinarith [h.nonneg x]

lemma Bow.F2_nonneg (c : ℝ) : 0 ≤ F2 f c := setIntegral_nonneg measurableSet_Iic fun x _ => mul_nonneg (by positivity) (h.nonneg x)

lemma Bow.F2_far : Tendsto (F2 f) atBot (𝓝 0) := by
  have t : Tendsto (fun c => ∫ x in Iic c, x ^ 2 * f x) atBot (𝓝 0) := tendsto_integral_Iic_zero tendsto_id
  refine squeeze_zero' (Eventually.of_forall h.F2_nonneg) ?_ t
  filter_upwards [eventually_le_atBot (0:ℝ)] with c hc
  refine setIntegral_mono_on (h.j2 c).integrableOn h.i2.integrableOn measurableSet_Iic fun x (hx : x ≤ c) => ?_
  refine mul_le_mul_of_nonneg_right ?_ (h.nonneg x)
  nlinarith

lemma Bow.F0_int (c : ℝ) : IntegrableOn (F0 f) (Iic c) ∧ F1 f c = ∫ x in Iic c, F0 f x := by
  have i : IntegrableOn (F0 f) (Iic c) := integrable_slope h.F1_deriv h.F0_cont h.F0_nonneg h.F1_nonneg c
  refine ⟨i, ?_⟩
  have := integral_Iic_of_hasDerivAt_of_tendsto' (fun x _ => h.F1_deriv x) i h.F1_far
  rw [this, sub_zero]

lemma Bow.F1_int (c : ℝ) : IntegrableOn (F1 f) (Iic c) ∧ F2 f c = ∫ x in Iic c, F1 f x := by
  have i : IntegrableOn (F1 f) (Iic c) := integrable_slope h.F2_deriv h.F1_cont h.F1_nonneg h.F2_nonneg c
  refine ⟨i, ?_⟩
  have := integral_Iic_of_hasDerivAt_of_tendsto' (fun x _ => h.F2_deriv x) i h.F2_far
  rw [this, sub_zero]

/-- `F / G` does not rise. -/
lemma Bow.rate {x c : ℝ} (hx : x ≤ c) : F0 f c * F1 f x ≤ F0 f x * F1 f c := by
  have fF := four_integral h.nonneg h.four (fun c => h.i0.integrableOn) (fun c => (rfl : F0 f c = _))
  have := falling_rate fF (fun c => (h.F0_int c).1) (fun c => (h.F0_int c).2) (t := x) (u := c) (e := c - x) (by linarith) (by linarith)
  simpa using this

/-- `H F ≤ G²`. -/
lemma Bow.key (c : ℝ) : F0 f c * F2 f c ≤ F1 f c ^ 2 := by
  have : F0 f c * F2 f c ≤ F1 f c * F1 f c := by
    conv_rhs => rw [(h.F0_int c).2]
    rw [(h.F1_int c).2, ← integral_const_mul, ← integral_mul_const]
    refine setIntegral_mono_on ((h.F1_int c).1.const_mul _) ((h.F0_int c).1.mul_const _) measurableSet_Iic fun x hx => ?_
    rw [← (h.F0_int c).2]; exact h.rate hx
  linarith [sq (F1 f c)]

/-! ## The variance below `c` -/

/-- The variance of the law cut to `I`. -/
noncomputable def varOn (f : ℝ → ℝ) (I : Set ℝ) : ℝ := (∫ x in I, x ^ 2 * f x) / (∫ x in I, f x) - ((∫ x in I, x * f x) / ∫ x in I, f x) ^ 2

omit h in
/-- With the mean taken away. -/
lemma varOn_eq (h : Bow f) {I : Set ℝ} (hI : ∫ x in I, f x ≠ 0) : varOn f I = (∫ x in I, (x - (∫ x in I, x * f x) / ∫ x in I, f x) ^ 2 * f x) / ∫ x in I, f x := by
  set m := (∫ x in I, x * f x) / ∫ x in I, f x with hm
  have e : ∫ x in I, (x - m) ^ 2 * f x = (∫ x in I, x ^ 2 * f x) - 2 * m * (∫ x in I, x * f x) + m ^ 2 * ∫ x in I, f x := by
    have i : IntegrableOn (fun x => x ^ 2 * f x - 2 * m * (x * f x)) I := h.i2.integrableOn.sub (h.i1.integrableOn.const_mul _)
    rw [← integral_const_mul, ← integral_const_mul, ← integral_sub h.i2.integrableOn (h.i1.integrableOn.const_mul _), ← integral_add i (h.i0.integrableOn.const_mul _)]
    congr 1; funext x; ring
  have e2 : ∫ x in I, x * f x = m * ∫ x in I, f x := by rw [hm]; field_simp
  rw [e, varOn, ← hm, e2]; field_simp; ring

lemma Bow.varOn_Iic {c : ℝ} (hc : F0 f c ≠ 0) : varOn f (Iic c) = 2 * F2 f c / F0 f c - (F1 f c / F0 f c) ^ 2 := by
  have e1 : ∫ x in Iic c, x * f x = c * F0 f c - F1 f c := by
    rw [F0, F1, ← integral_const_mul, ← integral_sub (h.i0.integrableOn.const_mul _) (h.j1 c).integrableOn]
    congr 1; funext x; ring
  have e2 : ∫ x in Iic c, x ^ 2 * f x = 2 * F2 f c - 2 * c * F1 f c + c ^ 2 * F0 f c := by
    have i : IntegrableOn (fun x => 2 * ((c - x) ^ 2 / 2 * f x) - 2 * c * ((c - x) * f x)) (Iic c) := ((h.j2 c).integrableOn.const_mul _).sub ((h.j1 c).integrableOn.const_mul _)
    rw [F0, F1, F2, ← integral_const_mul, ← integral_const_mul, ← integral_const_mul, ← integral_sub ((h.j2 c).integrableOn.const_mul _) ((h.j1 c).integrableOn.const_mul _),
      ← integral_add i (h.i0.integrableOn.const_mul _)]
    congr 1; funext x; ring
  rw [varOn, e1, e2]
  show _ / F0 f c - (_ / F0 f c) ^ 2 = _
  field_simp; ring

/-- Its slope, where the density has no jump. -/
lemma Bow.var_slope {c : ℝ} (hc : 0 < F0 f c) (hf : ContinuousAt f c) :
    HasDerivAt (fun c => 2 * F2 f c / F0 f c - (F1 f c / F0 f c) ^ 2) (2 * f c * (F1 f c ^ 2 - F0 f c * F2 f c) / F0 f c ^ 3) c := by
  have d0 : HasDerivAt (F0 f) (f c) c := by
    have e : F0 f = fun c => F0 f 0 + ∫ x in (0:ℝ)..c, f x := by
      funext c
      have := intervalIntegral.integral_Iic_sub_Iic (h.i0.integrableOn (s := Iic (0:ℝ))) (h.i0.integrableOn (s := Iic c))
      unfold F0; rw [← this]; ring
    rw [e]
    exact (intervalIntegral.integral_hasDerivAt_right h.i0.intervalIntegrable h.i0.aestronglyMeasurable.stronglyMeasurableAtFilter hf).const_add _
  refine ((((h.F2_deriv c).const_mul 2).div d0 hc.ne').sub (((h.F1_deriv c).div d0 hc.ne').pow 2)).congr_deriv ?_
  simp only [Pi.div_apply]; push_cast; field_simp; ring

/-- Between two places with no jump between them. -/
lemma Bow.var_piece {p q : ℝ} (hp : 0 < F0 f p) (hf : ∀ x ∈ Ioo p q, ContinuousAt f x) : MonotoneOn (fun c => 2 * F2 f c / F0 f c - (F1 f c / F0 f c) ^ 2) (Icc p q) ∧
    ((∀ x ∈ Ioo p q, 0 < f x ∧ F0 f x * F2 f x < F1 f x ^ 2) → StrictMonoOn (fun c => 2 * F2 f c / F0 f c - (F1 f c / F0 f c) ^ 2) (Icc p q)) := by
  have pos : ∀ x ∈ Icc p q, 0 < F0 f x := fun x hx => hp.trans_le (h.F0_mono hx.1)
  have c2 : Continuous (F2 f) := continuous_iff_continuousAt.2 fun c => (h.F2_deriv c).continuousAt
  have cont : ContinuousOn (fun c => 2 * F2 f c / F0 f c - (F1 f c / F0 f c) ^ 2) (Icc p q) :=
    ((c2.const_mul 2).continuousOn.div h.F0_cont.continuousOn fun x hx => (pos x hx).ne').sub ((h.F1_cont.continuousOn.div h.F0_cont.continuousOn fun x hx => (pos x hx).ne').pow 2)
  have d : ∀ x ∈ Ioo p q, HasDerivAt (fun c => 2 * F2 f c / F0 f c - (F1 f c / F0 f c) ^ 2) (2 * f x * (F1 f x ^ 2 - F0 f x * F2 f x) / F0 f x ^ 3) x := fun x hx => h.var_slope (pos x (Ioo_subset_Icc_self hx)) (hf x hx)
  constructor
  · refine monotoneOn_of_deriv_nonneg (convex_Icc p q) cont (fun x hx => ?_) fun x hx => ?_ <;> rw [interior_Icc] at hx
    · exact (d x hx).differentiableAt.differentiableWithinAt
    · rw [(d x hx).deriv]
      have := pos x (Ioo_subset_Icc_self hx)
      have := h.key x
      have := h.nonneg x
      exact div_nonneg (mul_nonneg (by linarith) (by linarith)) (by positivity)
  · intro hs
    refine strictMonoOn_of_deriv_pos (convex_Icc p q) cont fun x hx => ?_
    rw [interior_Icc] at hx
    rw [(d x hx).deriv]
    have := pos x (Ioo_subset_Icc_self hx)
    obtain ⟨h1, h2⟩ := hs x hx
    exact div_pos (mul_pos (by linarith) (by linarith)) (by positivity)

/-- The inequality is strict where the density has a start. -/
lemma Bow.key_strict {A c : ℝ} (hA : ∀ x < A, f x = 0) (hc : 0 < F0 f c) : F0 f c * F2 f c < F1 f c ^ 2 := by
  have F0A : ∀ x < A, F0 f x = 0 := fun x hx => setIntegral_eq_zero_of_forall_eq_zero fun y (hy : y ≤ x) => hA y (hy.trans_lt hx)
  have F0A' : F0 f A = 0 := by
    have := (h.F0_cont.continuousAt (x := A)).mono_left (nhdsWithin_le_nhds (s := Iio A))
    exact tendsto_nhds_unique this (tendsto_const_nhds.congr' (by filter_upwards [self_mem_nhdsWithin] with x hx using (F0A x hx).symm))
  have hAc : A < c := by by_contra hcon; push Not at hcon; have := h.F0_mono hcon; linarith
  have G0 : 0 < F1 f c := by
    refine lt_of_le_of_ne (h.F1_nonneg c) fun e => ?_
    have a := (integral_eq_zero_iff_of_nonneg_ae (μ := volume.restrict (Iic c)) (f := fun x => (c - x) * f x) (by filter_upwards [ae_restrict_mem measurableSet_Iic] with x (hx : x ≤ c) using mul_nonneg (by linarith) (h.nonneg x)) (h.j1 c).integrableOn).1 e.symm
    have ne : ∀ᵐ x ∂(volume.restrict (Iic c)), x ≠ c := by
      refine ae_restrict_of_ae ?_
      simp [ae_iff]
    have : F0 f c = 0 := by
      rw [F0]; refine integral_eq_zero_of_ae ?_
      filter_upwards [a, ne] with x h1 h2
      exact (mul_eq_zero.1 h1).resolve_left (sub_ne_zero.2 (Ne.symm h2))
    linarith
  -- just after the start `F(c) G(x) < F(x) G(c)`
  set d := F1 f c / F0 f c with hd
  have d0 : 0 < d := div_pos G0 hc
  -- a place where `F` is above 0, near the first such
  have ex : ∃ x, x ≤ c ∧ 0 < F0 f x ∧ F0 f c * F1 f x < F0 f x * F1 f c := by
    set S := {x | 0 < F0 f x} with hS
    have bd : BddBelow S := ⟨A, fun x hx => by by_contra hcon; push Not at hcon; have hx : 0 < F0 f x := hx; rw [F0A x hcon] at hx; exact lt_irrefl _ hx⟩
    obtain ⟨x, hx, hlt⟩ := exists_lt_of_csInf_lt ⟨c, hc⟩ (show sInf S < sInf S + d by linarith)
    have hx : 0 < F0 f x := hx
    set x' := min x c with hx'
    have p' : 0 < F0 f x' := by rcases min_choice x c with e | e <;> rw [hx', e] <;> assumption
    refine ⟨x', min_le_right _ _, p', ?_⟩
    have z : F0 f (sInf S) ≤ 0 := by
      by_contra hcon
      push Not at hcon
      obtain ⟨y, hy1, hy2⟩ := ((h.F0_cont.continuousAt.eventually (lt_mem_nhds hcon)).filter_mono (nhdsWithin_le_nhds (s := Iio (sInf S))) |>.and self_mem_nhdsWithin).exists
      exact absurd (csInf_le bd hy1) (not_le.2 hy2)
    have G1 : F1 f (sInf S) = 0 := by
      have := (h.F1_step (p := sInf S - 1) (q := sInf S) (by linarith)).2
      have z2 : F1 f (sInf S) ≤ 0 := by
        rw [F1]
        have : ∫ x in Iic (sInf S), f x = 0 := le_antisymm z (h.F0_nonneg _)
        have a := (integral_eq_zero_iff_of_nonneg (fun x => h.nonneg x) h.i0.integrableOn).1 this
        refine le_of_eq (integral_eq_zero_of_ae ?_)
        filter_upwards [a] with x hx
        simp only [Pi.zero_apply] at hx ⊢; rw [hx, mul_zero]
      exact le_antisymm z2 (h.F1_nonneg _)
    have lb : sInf S ≤ x' := csInf_le bd p'
    have up := (h.F1_step lb).2
    rw [G1, sub_zero] at up
    have : x' - sInf S < d := by have := min_le_left x c; linarith
    have e : F0 f x' * F1 f c = F0 f c * (d * F0 f x') := by rw [hd]; field_simp
    rw [e]
    refine mul_lt_mul_of_pos_left (up.trans_lt (mul_lt_mul_of_pos_right this p')) hc
  obtain ⟨x0, hx0, px, lt⟩ := ex
  have : F0 f c * F2 f c < F1 f c * F1 f c := by
    conv_rhs => rw [(h.F0_int c).2]
    rw [(h.F1_int c).2, ← integral_const_mul, ← integral_mul_const]
    refine lt_of_sub_pos ?_
    rw [← integral_sub ((h.F0_int c).1.mul_const _) ((h.F1_int c).1.const_mul _)]
    have nn : ∀ x ≤ c, 0 ≤ F0 f x * (∫ x in Iic c, F0 f x) - F0 f c * F1 f x := fun x hx => by rw [← (h.F0_int c).2]; linarith [h.rate hx]
    have cont : Continuous fun x => F0 f x * (∫ x in Iic c, F0 f x) - F0 f c * F1 f x := (h.F0_cont.mul_const _).sub (h.F1_cont.const_mul _)
    have near : ∀ᶠ x in 𝓝 x0, 0 < F0 f x * (∫ x in Iic c, F0 f x) - F0 f c * F1 f x := cont.continuousAt.eventually (lt_mem_nhds (by rw [← (h.F0_int c).2]; linarith))
    have i : IntegrableOn (fun x => F0 f x * (∫ x in Iic c, F0 f x) - F0 f c * F1 f x) (Iic c) := ((h.F0_int c).1.mul_const _).sub ((h.F1_int c).1.const_mul _)
    rw [setIntegral_pos_iff_support_of_nonneg_ae (by filter_upwards [ae_restrict_mem measurableSet_Iic] with x hx using nn x hx) i]
    obtain ⟨l, hl, hs⟩ := (mem_nhdsLT_iff_exists_Ioo_subset).1 (near.filter_mono (nhdsWithin_le_nhds (s := Iio x0)))
    refine lt_of_lt_of_le ?_ (measure_mono (show Ioo l x0 ⊆ _ from fun x hx => ⟨(hs hx).ne', hx.2.le.trans hx0⟩))
    simp [Real.volume_Ioo, show l < x0 from hl]
  linarith [sq (F1 f c)]

/-- Where the density has no jump: inside the interval that it is on. -/
lemma Bow.no_jump {p q : ℝ} (hpos : ∀ x ∈ Ioo p q, 0 < f x) : ∀ x ∈ Ioo p q, ContinuousAt f x := by
  obtain ⟨J, φ, hc, rfl⟩ := h.shape
  have sub : Ioo p q ⊆ J := fun x hx => by by_contra hn; exact absurd (hpos x hx) (by rw [indicator_of_notMem hn]; exact lt_irrefl _)
  intro x hx
  have c1 : ContinuousOn φ (Ioo p q) := (hc.subset sub (convex_Ioo p q)).continuousOn isOpen_Ioo
  have c2 := (c1.continuousAt (isOpen_Ioo.mem_nhds hx)).rexp
  exact c2.congr (by filter_upwards [isOpen_Ioo.mem_nhds hx] with y hy; rw [indicator_of_mem (sub hy)])

/-- **The variance does not fall as the upper end rises**, and it rises where there is more of the law, if that has a start. -/
lemma Bow.var_mono {p q : ℝ} (hp : 0 < F0 f p) (hpq : p ≤ q) : varOn f (Iic p) ≤ varOn f (Iic q) ∧ ((∃ A, ∀ x < A, f x = 0) → F0 f p < F0 f q → varOn f (Iic p) < varOn f (Iic q)) := by
  have hq := hp.trans_le (h.F0_mono hpq)
  rw [h.varOn_Iic hp.ne', h.varOn_Iic hq.ne']
  -- the end of the law
  obtain ⟨B, hB, below, above⟩ : ∃ B ∈ Icc p q, (∀ x ∈ Ioo p B, 0 < f x) ∧ ∀ x ∈ Ioo B q, f x = 0 := by
    have ex : ∃ y ≤ p, 0 < f y := by
      by_contra hcon
      push Not at hcon
      have : F0 f p = 0 := setIntegral_eq_zero_of_forall_eq_zero fun x (hx : x ≤ p) => le_antisymm (hcon x hx) (h.nonneg x)
      linarith
    obtain ⟨y, hy, py⟩ := ex
    -- once 0 it stays 0
    have stay : ∀ x x', p ≤ x → x ≤ x' → f x = 0 → f x' = 0 := fun x x' h1 h2 h3 => by
      have := h.four y x x' (hy.trans h1) h2
      rw [h3, zero_mul] at this
      exact le_antisymm (by by_contra hc; push Not at hc; exact absurd this (not_le.2 (mul_pos py hc))) (h.nonneg _)
    by_cases hz : ∃ x ∈ Icc p q, f x = 0
    · set S := {x | x ∈ Icc p q ∧ f x = 0} with hS
      have ne : S.Nonempty := by obtain ⟨x, hx, h0⟩ := hz; exact ⟨x, hx, h0⟩
      have bd : BddBelow S := ⟨p, fun x hx => hx.1.1⟩
      have m1 : p ≤ sInf S := le_csInf ne fun x hx => hx.1.1
      have m2 : sInf S ≤ q := by obtain ⟨x, hx⟩ := ne; exact (csInf_le bd hx).trans hx.1.2
      refine ⟨sInf S, ⟨m1, m2⟩, fun x hx => ?_, fun x hx => ?_⟩
      · refine lt_of_le_of_ne (h.nonneg x) fun e => ?_
        exact absurd (csInf_le bd ⟨⟨hx.1.le, hx.2.le.trans m2⟩, e.symm⟩) (not_le.2 hx.2)
      · obtain ⟨z, hz, hlt⟩ := exists_lt_of_csInf_lt ne hx.1
        exact stay z x hz.1.1 hlt.le hz.2
    · push Not at hz
      exact ⟨q, ⟨hpq, le_rfl⟩, fun x hx => lt_of_le_of_ne (h.nonneg x) (Ne.symm (hz x (Ioo_subset_Icc_self hx))), fun x hx => absurd hx.1 (not_lt.2 hx.2.le)⟩
  have pB := hp.trans_le (h.F0_mono hB.1)
  have m1 := h.var_piece hp (h.no_jump below)
  have m2 := (h.var_piece (q := q) pB fun x hx => ContinuousAt.congr (f := fun _ => (0:ℝ)) (g := f) continuousAt_const (by filter_upwards [isOpen_Ioo.mem_nhds hx] with y hy using (above y hy).symm)).1
  have a1 := m1.1 ⟨le_rfl, hB.1⟩ ⟨hB.1, le_rfl⟩ hB.1
  have a2 := m2 ⟨le_rfl, hB.2⟩ ⟨hB.2, le_rfl⟩ hB.2
  refine ⟨a1.trans a2, fun ⟨A, hA⟩ hlt => ?_⟩
  have lt : p < B := by
    refine lt_of_le_of_ne hB.1 fun e => ?_
    rw [h.F0_sub hpq, integral_Ioc_eq_integral_Ioo, setIntegral_eq_zero_of_forall_eq_zero (fun x hx => above x (by rwa [← e]))] at hlt
    linarith
  exact (m1.2 (fun x hx => ⟨below x hx, h.key_strict hA (hp.trans_le (h.F0_mono hx.1.le))⟩) ⟨le_rfl, hB.1⟩ ⟨hB.1, le_rfl⟩ lt).trans_le a2

/-- The upper end taken off. -/
lemma Bow.cut_top {p : ℝ} (hp : 0 < F0 f p) : varOn f (Iic p) ≤ varOn f univ ∧ ((∃ A, ∀ x < A, f x = 0) → F0 f p < ∫ x, f x → varOn f (Iic p) < varOn f univ) := by
  have lim : ∀ {g : ℝ → ℝ}, Integrable g → Tendsto (fun c : ℝ => ∫ x in Iic c, g x) atTop (𝓝 (∫ x, g x)) := fun hg => (aecover_Iic (μ := volume) (tendsto_id (α := ℝ) (x := atTop))).integral_tendsto_of_countably_generated hg
  have hT : 0 < ∫ x, f x := hp.trans_le (setIntegral_le_integral h.i0 (Eventually.of_forall h.nonneg))
  have tv : Tendsto (fun c => varOn f (Iic c)) atTop (𝓝 (varOn f univ)) := by
    unfold varOn
    simp only [setIntegral_univ]
    exact ((lim h.i2).div (lim h.i0) hT.ne').sub (((lim h.i1).div (lim h.i0) hT.ne').pow 2)
  refine ⟨ge_of_tendsto tv (by filter_upwards [eventually_ge_atTop p] with q hq using (h.var_mono hp hq).1), fun hA hlt => ?_⟩
  obtain ⟨q, h1, h2⟩ := (((lim h.i0).eventually (lt_mem_nhds hlt)).and (eventually_ge_atTop p)).exists
  exact ((h.var_mono hp h2).2 hA h1).trans_le (ge_of_tendsto tv (by filter_upwards [eventually_ge_atTop q] with q' hq using (h.var_mono (hp.trans_le (h.F0_mono h2)) hq).1))

/-! ## The other end, and both -/

/-- Seen from the other side. -/
lemma Bow.mirror : Bow fun x => f (-x) where
  shape := by
    obtain ⟨J, φ, hc, rfl⟩ := h.shape
    refine ⟨-J, fun x => φ (-x), ⟨hc.1.neg, fun x hx y hy a b ha hb hab => ?_⟩, ?_⟩
    · have := hc.2 (x := -x) (Set.mem_neg.1 hx) (y := -y) (Set.mem_neg.1 hy) ha hb hab
      simp only [smul_eq_mul] at this ⊢
      rwa [show a * -x + b * -y = -(a * x + b * y) by ring] at this
    · funext x; rfl
  i0 := h.i0.comp_neg
  i1 := by have := h.i1.comp_neg.neg; exact this.congr (Eventually.of_forall fun x => by simp)
  i2 := by have := h.i2.comp_neg; exact this.congr (Eventually.of_forall fun x => by simp)

omit h in
lemma varOn_mirror (f : ℝ → ℝ) (I : Set ℝ) : varOn (fun x => f (-x)) (-I) = varOn f I := by
  have k : ∀ g : ℝ → ℝ, ∫ x in -I, g (-x) = ∫ x in I, g x := fun g => by
    have := (Measure.measurePreserving_neg (volume : Measure ℝ)).setIntegral_preimage_emb (MeasurableEquiv.neg ℝ).measurableEmbedding g I
    exact this
  have a := k f
  have b := k fun x => x * f x
  have c := k fun x => x ^ 2 * f x
  have b' : ∫ x in -I, x * f (-x) = -∫ x in I, x * f x := by rw [← b, ← integral_neg]; congr 1; funext x; ring
  have c' : ∫ x in -I, x ^ 2 * f (-x) = ∫ x in I, x ^ 2 * f x := by rw [← c]; congr 1; funext x; ring
  unfold varOn; rw [a, b', c']; ring

/-- The lower end taken off. -/
lemma Bow.cut_bottom {p : ℝ} (hp : 0 < ∫ x in Ici p, f x) : varOn f (Ici p) ≤ varOn f univ ∧ ((∃ B, ∀ x > B, f x = 0) → ∫ x in Ici p, f x < ∫ x, f x → varOn f (Ici p) < varOn f univ) := by
  have e : ∫ x in Iic (-p), f (-x) = ∫ x in Ici p, f x := by
    have := (Measure.measurePreserving_neg (volume : Measure ℝ)).setIntegral_preimage_emb (MeasurableEquiv.neg ℝ).measurableEmbedding f (Ici p)
    rw [← this]; congr 2; ext x; simp [le_neg]
  have k := h.mirror.cut_top (p := -p) (by rw [F0, e]; exact hp)
  have s1 : varOn (fun x => f (-x)) (Iic (-p)) = varOn f (Ici p) := by rw [← varOn_mirror f (Ici p)]; congr 1; simp
  have s2 : varOn (fun x => f (-x)) univ = varOn f univ := by rw [← varOn_mirror f univ]; congr 1
  rw [F0, e, s1, s2, integral_neg_eq_self (f := f) (μ := volume)] at k
  exact ⟨k.1, fun ⟨B, hB⟩ => k.2 ⟨-B, fun x hx => hB _ (by linarith)⟩⟩

/-- Cut below `c` it is a law of the kind again. -/
lemma Bow.below (c : ℝ) : Bow ((Iic c).indicator f) where
  shape := by
    obtain ⟨J, φ, hc, rfl⟩ := h.shape
    exact ⟨Iic c ∩ J, φ, hc.subset inter_subset_right ((convex_Iic c).inter hc.1), indicator_indicator _ _ _⟩
  i0 := h.i0.indicator measurableSet_Iic
  i1 := (h.i1.indicator (measurableSet_Iic (a := c))).congr (Eventually.of_forall fun x => by by_cases hx : x ≤ c <;> simp [indicator, hx])
  i2 := (h.i2.indicator (measurableSet_Iic (a := c))).congr (Eventually.of_forall fun x => by by_cases hx : x ≤ c <;> simp [indicator, hx])

omit h in
lemma varOn_below (f : ℝ → ℝ) (c : ℝ) (I : Set ℝ) : varOn ((Iic c).indicator f) I = varOn f (I ∩ Iic c) := by
  have k : ∀ g : ℝ → ℝ, ∫ x in I, g x * (Iic c).indicator f x = ∫ x in I ∩ Iic c, g x * f x := fun g => by
    rw [← setIntegral_indicator measurableSet_Iic]
    congr 1; funext x; by_cases hx : x ∈ Iic c <;> simp [hx]
  have a := k fun _ => 1
  simp only [one_mul] at a
  unfold varOn; rw [a, k, k]

end Bow

/-- **Lemma 3** of growth.rst. The density `f` is on the interval `J` (`Bow`), and the time is known to be from `a` to `c`. Its variance is at most that over `J`. It is less if `J` is bounded and the stretch from `a` to `c` has less of the law, and if `J` has an end and something of the law is before `a`. For a stretch with one end only see `Bow.cut_top` and `Bow.cut_bottom`. -/
theorem growth_cut_variance {f : ℝ → ℝ} (h : Bow f) {a c : ℝ} (hp : 0 < ∫ x in Icc a c, f x) :
    varOn f (Icc a c) ≤ varOn f univ ∧
    ((∃ A B, ∀ x, f x ≠ 0 → A ≤ x ∧ x ≤ B) → ∫ x in Icc a c, f x < ∫ x, f x → varOn f (Icc a c) < varOn f univ) ∧
    ((∃ B, ∀ x > B, f x = 0) → 0 < ∫ x in Iio a, f x → varOn f (Icc a c) < varOn f univ) := by
  have hg := h.below c
  have e0 : ∫ x in Ici a, (Iic c).indicator f x = ∫ x in Icc a c, f x := by rw [setIntegral_indicator measurableSet_Iic]; rfl
  have e1 : ∫ x, (Iic c).indicator f x = F0 f c := integral_indicator measurableSet_Iic
  have v1 : varOn ((Iic c).indicator f) (Ici a) = varOn f (Icc a c) := varOn_below f c (Ici a)
  have v2 : varOn ((Iic c).indicator f) univ = varOn f (Iic c) := by rw [varOn_below, univ_inter]
  have pc : 0 < F0 f c := hp.trans_le (setIntegral_mono_set h.i0.integrableOn (Eventually.of_forall h.nonneg) (Eventually.of_forall fun x hx => hx.2))
  have bot := hg.cut_bottom (p := a) (by rw [e0]; exact hp)
  rw [v1, v2, e0, e1] at bot
  have top := h.cut_top pc
  have hB : ∃ B, ∀ x > B, (Iic c).indicator f x = 0 := ⟨c, fun x hx => indicator_of_notMem (notMem_Iic.2 hx) _⟩
  refine ⟨bot.1.trans top.1, fun ⟨A, B, hAB⟩ hlt => ?_, fun _ hlt => ?_⟩
  · rcases (setIntegral_mono_set h.i0.integrableOn (Eventually.of_forall h.nonneg) (Eventually.of_forall fun x (hx : x ∈ Icc a c) => (show x ∈ Iic c from hx.2)) : ∫ x in Icc a c, f x ≤ ∫ x in Iic c, f x).eq_or_lt with e | e
    · refine bot.1.trans_lt (top.2 ⟨A, fun x hx => by by_contra h0; exact absurd (hAB x h0).1 (not_le.2 hx)⟩ ?_)
      rw [F0, ← e]; exact hlt
    · exact (bot.2 hB e).trans_le top.1
  · refine (bot.2 hB ?_).trans_le top.1
    have u : Iio a ∪ Icc a c ⊆ Iic (max a c) := by
      rintro x (hx | hx)
      · exact (show x < a from hx).le.trans (le_max_left _ _)
      · exact hx.2.trans (le_max_right _ _)
    have hac : a ≤ c := by
      by_contra hcon
      rw [Icc_eq_empty (by linarith), setIntegral_empty] at hp; exact lt_irrefl _ hp
    have : F0 f c = (∫ x in Iio a, f x) + ∫ x in Icc a c, f x := by
      rw [F0, ← setIntegral_union (by rw [Set.disjoint_left]; intro x h1 h2; exact absurd h2.1 (not_le.2 h1)) measurableSet_Icc h.i0.integrableOn h.i0.integrableOn, Iio_union_Icc_eq_Iic hac]
    linarith

end Surpyval.GrowthCut

#print axioms Surpyval.GrowthCut.growth_cut_variance
