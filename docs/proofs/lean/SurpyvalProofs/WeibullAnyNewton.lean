import SurpyvalProofs.WeibullAnyNear

/-!
# Near enough to a peak, Theorem 1: one peak in the ball, how far it is, and Newton's steps

`docs/proofs/weibull_direct_any.rst`, Theorem 1. See `WeibullAnyNear.lean` for the lengths.
-/

open Real Set Filter Topology

namespace Surpyval.WeibullAnyNewton

open WeibullAnyNear

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- The first, second and third slopes of `ℓ` at `p`. -/
noncomputable def slope (ℓ : V → ℝ) (p : V) : V →L[ℝ] ℝ := fderiv ℝ ℓ p
noncomputable def bend (ℓ : V → ℝ) (p : V) : V →L[ℝ] V →L[ℝ] ℝ := fderiv ℝ (fderiv ℝ ℓ) p
noncomputable def third (ℓ : V → ℝ) (p : V) : V →L[ℝ] V →L[ℝ] V →L[ℝ] ℝ := fderiv ℝ (fderiv ℝ (fderiv ℝ ℓ)) p

/-- `|v| = √(v'Jv)`, `J` minus the second slopes at `p0`. -/
noncomputable def len (ℓ : V → ℝ) (p0 v : V) : ℝ := size (-bend ℓ p0) v

/-- `s` is Newton's step at `p`: `J(p) s` is the slope. -/
def StepAt (ℓ : V → ℝ) (p s : V) : Prop := ∀ w, -bend ℓ p s w = slope ℓ p w

open Classical in
/-- Where Newton's step leads (`p` itself where there is no step). -/
noncomputable def newton (ℓ : V → ℝ) (p : V) : V := if h : ∃ s, StepAt ℓ p s then p + h.choose else p

/-- What Theorem 1 asks. -/
structure Near (ℓ : V → ℝ) (D : Set V) (p0 s : V) (ρ Λ : ℝ) : Prop where
  opn : IsOpen D
  smooth : ContDiffOn ℝ 3 ℓ D
  bends : ∀ v, v ≠ 0 → 0 < -bend ℓ p0 v v
  step : StepAt ℓ p0 s
  rho_pos : 0 < ρ
  rho : 2 * len ℓ p0 s ≤ ρ
  ball : ∀ p, len ℓ p0 (p - p0) ≤ ρ → p ∈ D
  lam_nonneg : 0 ≤ Λ
  bound : ∀ p, len ℓ p0 (p - p0) ≤ ρ → ∀ v, |third ℓ p v v v| ≤ Λ * len ℓ p0 v ^ 3
  small : Λ * ρ ≤ 1 / 2

/-! ## Slopes along lines -/

section
variable {ℓ : V → ℝ} {D : Set V} (hD : IsOpen D) (hc : ContDiffOn ℝ 3 ℓ D)
include hD hc

lemma slopes_at {p : V} (hp : p ∈ D) : HasFDerivAt ℓ (slope ℓ p) p ∧ HasFDerivAt (slope ℓ) (bend ℓ p) p ∧ HasFDerivAt (bend ℓ) (third ℓ p) p := by
  have c0 : ContDiffAt ℝ 3 ℓ p := hc.contDiffAt (hD.mem_nhds hp)
  have c1 : ContDiffAt ℝ 2 (fderiv ℝ ℓ) p := c0.fderiv_right (by norm_num)
  have c2 : ContDiffAt ℝ 1 (fderiv ℝ (fderiv ℝ ℓ)) p := c1.fderiv_right (by norm_num)
  exact ⟨(c0.differentiableAt (by norm_num)).hasFDerivAt, (c1.differentiableAt (by norm_num)).hasFDerivAt, (c2.differentiableAt (by norm_num)).hasFDerivAt⟩

lemma bend_symm {p : V} (hp : p ∈ D) (v w : V) : bend ℓ p v w = bend ℓ p w v := by
  have c0 : ContDiffAt ℝ 3 ℓ p := hc.contDiffAt (hD.mem_nhds hp)
  exact (c0.isSymmSndFDerivAt (by simp; norm_num)).eq v w

lemma third_triple {p : V} (hp : p ∈ D) : Triple (third ℓ p) where
  first u v w := by
    have c0 : ContDiffAt ℝ 3 ℓ p := hc.contDiffAt (hD.mem_nhds hp)
    have c1 : ContDiffAt ℝ 2 (fderiv ℝ ℓ) p := c0.fderiv_right (by norm_num)
    exact congrArg (fun f : V →L[ℝ] ℝ => f w) ((c1.isSymmSndFDerivAt (by simp)).eq u v)
  last u v w := by
    have d := (slopes_at hD hc hp).2.2
    have e : (fun q => bend ℓ q v w) =ᶠ[𝓝 p] fun q => bend ℓ q w v := (hD.eventually_mem hp).mono fun q hq => bend_symm hD hc hq v w
    have d1 : ∀ v w : V, HasFDerivAt (fun q => bend ℓ q v w) (((ContinuousLinearMap.apply ℝ ℝ w).comp (ContinuousLinearMap.apply ℝ (V →L[ℝ] ℝ) v)).comp (third ℓ p)) p := fun v w => by
      set L := (ContinuousLinearMap.apply ℝ ℝ w).comp (ContinuousLinearMap.apply ℝ (V →L[ℝ] ℝ) v)
      exact (L.hasFDerivAt (x := bend ℓ p)).comp p d
    have := (d1 v w).unique ((d1 w v).congr_of_eventuallyEq e)
    exact congrArg (fun f : V →L[ℝ] ℝ => f u) this

lemma along {p v : V} {t : ℝ} (ht : p + t • v ∈ D) :
    HasDerivAt (fun t : ℝ => ℓ (p + t • v)) (slope ℓ (p + t • v) v) t ∧ (∀ w, HasDerivAt (fun t : ℝ => slope ℓ (p + t • v) w) (bend ℓ (p + t • v) v w) t) ∧
      ∀ w x, HasDerivAt (fun t : ℝ => bend ℓ (p + t • v) w x) (third ℓ (p + t • v) v w x) t := by
  obtain ⟨d0, d1, d2⟩ := slopes_at hD hc ht
  have l : HasDerivAt (fun t : ℝ => p + t • v) v t := by simpa using ((hasDerivAt_id t).smul_const v).const_add p
  refine ⟨d0.comp_hasDerivAt t l, fun w => ?_, fun w x => ?_⟩
  · exact (ContinuousLinearMap.apply ℝ ℝ w).hasFDerivAt.comp_hasDerivAt t (d1.comp_hasDerivAt t l)
  · set L := (ContinuousLinearMap.apply ℝ ℝ x).comp (ContinuousLinearMap.apply ℝ (V →L[ℝ] ℝ) w)
    exact ((L.hasFDerivAt (x := bend ℓ (p + t • v))).comp (p + t • v) d2).comp_hasDerivAt t l
end

/-! ## In the ball -/

section
variable {ℓ : V → ℝ} {D : Set V} {p0 s : V} {ρ Λ : ℝ} (h : Near ℓ D p0 s ρ Λ)
include h

lemma Near.centre : p0 ∈ D := h.ball p0 (by rw [sub_self, len, size_zero]; exact h.rho_pos.le)

lemma Near.product : Product (-bend ℓ p0) where
  symm v w := by simp only [neg_apply]; rw [bend_symm h.opn h.smooth h.centre]
  pos v hv := h.bends v hv

omit h in
/-- The ball. -/
def Ball (ℓ : V → ℝ) (p0 : V) (ρ : ℝ) : Set V := {p | len ℓ p0 (p - p0) ≤ ρ}

lemma Near.seg {p q : V} (hp : p ∈ Ball ℓ p0 ρ) (hq : q ∈ Ball ℓ p0 ρ) {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) : p + t • (q - p) ∈ Ball ℓ p0 ρ := by
  have e : p + t • (q - p) - p0 = (p - p0) + t • ((q - p0) - (p - p0)) := by module
  show len ℓ p0 _ ≤ ρ
  rw [e]; exact size_seg h.product hp hq h0 h1

lemma Near.third_mixed {p : V} (hp : p ∈ Ball ℓ p0 ρ) (u v w : V) : |third ℓ p u v w| ≤ Λ * len ℓ p0 u * len ℓ p0 v * len ℓ p0 w :=
  weibullAny_cubic_mixed h.product (third_triple h.opn h.smooth (h.ball p hp)) h.lam_nonneg (h.bound p hp) u v w

/-- The second slopes change by at most `Λ` times the distance. -/
lemma Near.bend_moves {p q : V} (hp : p ∈ Ball ℓ p0 ρ) (hq : q ∈ Ball ℓ p0 ρ) (v w : V) : |bend ℓ q v w - bend ℓ p v w| ≤ Λ * len ℓ p0 (q - p) * len ℓ p0 v * len ℓ p0 w := by
  have := norm_image_sub_le_of_norm_deriv_le_segment_01' (f := fun t : ℝ => bend ℓ (p + t • (q - p)) v w) (f' := fun t => third ℓ (p + t • (q - p)) (q - p) v w) (C := Λ * len ℓ p0 (q - p) * len ℓ p0 v * len ℓ p0 w)
    (fun t ht => ((along h.opn h.smooth (h.ball _ (h.seg hp hq ht.1 ht.2))).2.2 v w).hasDerivWithinAt) (fun t ht => h.third_mixed (h.seg hp hq ht.1 ht.2.le) _ _ _)
  simpa using this

lemma Near.mid : p0 ∈ Ball ℓ p0 ρ := by show len ℓ p0 (p0 - p0) ≤ ρ; rw [sub_self, len, size_zero]; exact h.rho_pos.le

/-- In the ball `ℓ` bends down by at least the share `1 - Λ |p - p0|` of what it does at `p0`. -/
lemma Near.bends_at {p : V} (hp : p ∈ Ball ℓ p0 ρ) (v : V) : (1 - Λ * len ℓ p0 (p - p0)) * len ℓ p0 v ^ 2 ≤ -bend ℓ p v v := by
  have a := (abs_le.mp (h.bend_moves h.mid hp v v)).2
  have b : len ℓ p0 v ^ 2 = -bend ℓ p0 v v := size_sq h.product v
  nlinarith

lemma Near.lam_dist {p : V} (hp : p ∈ Ball ℓ p0 ρ) : Λ * len ℓ p0 (p - p0) ≤ 1 / 2 := (mul_le_mul_of_nonneg_left hp h.lam_nonneg).trans h.small

/-- `ℓ` is below its tangent planes in the ball, by at least a quarter of the square of the distance. -/
lemma Near.below_plane {p q : V} (hp : p ∈ Ball ℓ p0 ρ) (hq : q ∈ Ball ℓ p0 ρ) {κ : ℝ} (hκ : ∀ t ∈ Icc (0 : ℝ) 1, κ * len ℓ p0 (q - p) ^ 2 ≤ -bend ℓ (p + t • (q - p)) (q - p) (q - p)) :
    ℓ q ≤ ℓ p + slope ℓ p (q - p) - κ / 2 * len ℓ p0 (q - p) ^ 2 := by
  set L := len ℓ p0 (q - p) ^ 2
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, p + t • (q - p) ∈ D := fun t ht => h.ball _ (h.seg hp hq ht.1 ht.2)
  -- first the slope, then the function
  have a1 : AntitoneOn (fun t : ℝ => slope ℓ (p + t • (q - p)) (q - p) + κ * L * t) (Icc 0 1) :=
    antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 1) (fun t ht => (((along h.opn h.smooth (mem t ht)).2.1 (q - p)).continuousAt.add (by fun_prop)).continuousWithinAt)
      (fun t ht => ((((along h.opn h.smooth (mem t (interior_subset ht))).2.1 (q - p)).add ((hasDerivAt_id t).const_mul (κ * L)))).hasDerivWithinAt)
      fun t ht => by have := hκ t (interior_subset ht); linarith
  have a2 : AntitoneOn (fun t : ℝ => ℓ (p + t • (q - p)) - slope ℓ p (q - p) * t + κ * L * t ^ 2 / 2) (Icc 0 1) :=
    antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 1) (fun t ht => (((along h.opn h.smooth (mem t ht)).1.continuousAt.sub (by fun_prop)).add (by fun_prop)).continuousWithinAt)
      (fun t ht => ((((along h.opn h.smooth (mem t (interior_subset ht))).1.sub ((hasDerivAt_id t).const_mul (slope ℓ p (q - p)))).add (((hasDerivAt_pow 2 t).const_mul (κ * L)).div_const 2))).hasDerivWithinAt)
      fun t ht => by
        have k := a1 (left_mem_Icc.mpr zero_le_one) (interior_subset ht) (interior_subset ht).1
        simp only [zero_smul, add_zero, mul_zero] at k
        rw [show ((2 : ℕ) : ℝ) * t ^ (2 - 1) = 2 * t by norm_num]; linarith
  have k := a2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simp only [zero_smul, add_zero, mul_zero, one_smul, mul_one, sub_zero, add_sub_cancel, one_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div] at k
  linarith

lemma Near.below_quarter {p q : V} (hp : p ∈ Ball ℓ p0 ρ) (hq : q ∈ Ball ℓ p0 ρ) : ℓ q ≤ ℓ p + slope ℓ p (q - p) - 1 / 4 * len ℓ p0 (q - p) ^ 2 := by
  have := h.below_plane hp hq (κ := 1 / 2) fun t ht => by
    have m := h.seg hp hq ht.1 ht.2
    have := h.bends_at m (q - p)
    have k := h.lam_dist m
    nlinarith [sq_nonneg (len ℓ p0 (q - p))]
  linarith

lemma Near.len_pos {v : V} (hv : v ≠ 0) : 0 < len ℓ p0 v := WeibullAnyNear.size_pos h.product hv

/-- **Theorem 1 (a)**, `ℓ` is strictly concave in the ball. -/
lemma Near.concave : StrictConcaveOn ℝ (Ball ℓ p0 ρ) ℓ := by
  have cv : Convex ℝ (Ball ℓ p0 ρ) := fun p hp q hq a b ha hb hab => by
    have := h.seg hp hq hb (by linarith)
    rwa [show p + b • (q - p) = a • p + b • q by rw [show a = 1 - b by linarith]; module] at this
  refine ⟨cv, fun p hp q hq hpq a b ha hb hab => ?_⟩
  have m := cv hp hq ha.le hb.le hab
  set z := a • p + b • q
  have e1 : p - z = b • (p - q) := by simp only [z]; rw [show a = 1 - b by linarith]; module
  have e2 : q - z = -(a • (p - q)) := by simp only [z]; rw [show b = 1 - a by linarith]; module
  have k1 := h.below_quarter m hp
  have k2 := h.below_quarter m hq
  have p1 : 0 < len ℓ p0 (p - z) ^ 2 := pow_pos (h.len_pos (by rw [e1]; exact smul_ne_zero hb.ne' (sub_ne_zero.mpr hpq))) 2
  have p2 := sq_nonneg (len ℓ p0 (q - z))
  rw [e1] at k1
  rw [e2] at k2
  rw [e1] at p1
  rw [e2] at p2
  simp only [map_neg, map_smul, smul_eq_mul] at k1 k2 ⊢
  have k1' := mul_lt_mul_of_pos_left (show ℓ p < ℓ z + b * slope ℓ z (p - q) by linarith) ha
  have k2' := mul_le_mul_of_nonneg_left (show ℓ q ≤ ℓ z + -(a * slope ℓ z (p - q)) by linarith) hb.le
  have : a * ℓ z + b * ℓ z = ℓ z := by rw [← add_mul, hab, one_mul]
  linarith

/-- The slope at `q` from what is known at `p`: off by at most `Λ / 2` times the square of the distance, the second slopes taken at `r`, that is `p` or `q`. -/
lemma Near.slope_moves {p q : V} (hp : p ∈ Ball ℓ p0 ρ) (hq : q ∈ Ball ℓ p0 ρ) (w : V) : |slope ℓ q w - slope ℓ p w - bend ℓ p (q - p) w| ≤ Λ / 2 * len ℓ p0 (q - p) ^ 2 * len ℓ p0 w := by
  set C := Λ * len ℓ p0 (q - p) ^ 2 * len ℓ p0 w
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, p + t • (q - p) ∈ Ball ℓ p0 ρ := fun t ht => h.seg hp hq ht.1 ht.2
  have bd : ∀ t ∈ Icc (0 : ℝ) 1, |bend ℓ (p + t • (q - p)) (q - p) w - bend ℓ p (q - p) w| ≤ C * t := fun t ht => by
    have := h.bend_moves hp (mem t ht) (q - p) w
    rw [add_sub_cancel_left, len, size_smul, abs_of_nonneg ht.1] at this
    refine this.trans (le_of_eq ?_); simp only [C, len]; ring
  have side : ∀ σ : ℝ, |σ| = 1 → σ * (slope ℓ q w - slope ℓ p w - bend ℓ p (q - p) w) ≤ C / 2 := fun σ hσ => by
    have a : AntitoneOn (fun t : ℝ => σ * (slope ℓ (p + t • (q - p)) w - bend ℓ p (q - p) w * t) - C * t ^ 2 / 2) (Icc 0 1) :=
      antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 1)
        (fun t ht => ((continuousAt_const.mul (((along h.opn h.smooth (h.ball _ (mem t ht))).2.1 w).continuousAt.sub (by fun_prop))).sub (by fun_prop)).continuousWithinAt)
        (fun t ht => (((((along h.opn h.smooth (h.ball _ (mem t (interior_subset ht)))).2.1 w).sub ((hasDerivAt_id t).const_mul (bend ℓ p (q - p) w))).const_mul σ).sub (((hasDerivAt_pow 2 t).const_mul C).div_const 2)).hasDerivWithinAt)
        fun t ht => by
          have k := bd t (interior_subset ht)
          have : σ * (bend ℓ (p + t • (q - p)) (q - p) w - bend ℓ p (q - p) w) ≤ C * t := by
            refine (le_abs_self _).trans ?_; rw [abs_mul, hσ, one_mul]; exact k
          rw [show ((2 : ℕ) : ℝ) * t ^ (2 - 1) = 2 * t by norm_num]; linarith
    have k := a (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
    simp only [zero_smul, add_zero, mul_zero, one_smul, mul_one, sub_zero, add_sub_cancel, one_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div] at k
    linarith
  have k1 := side 1 (by simp)
  have k2 := side (-1) (by simp)
  have e : Λ / 2 * len ℓ p0 (q - p) ^ 2 * len ℓ p0 w = C / 2 := by simp only [C]; ring
  rw [e, abs_le]; constructor <;> linarith

/-! ## (a) and (b) -/

/-- The slope at `p0` along `v` is the product with the step. -/
lemma Near.slope_step (v : V) : slope ℓ p0 v ≤ len ℓ p0 s * len ℓ p0 v := by
  rw [← h.step v]; exact (abs_le.mp (product_le h.product s v)).2

/-- Two points of the ball with the slope 0 are the same. -/
lemma Near.one_flat {p q : V} (hp : p ∈ Ball ℓ p0 ρ) (hq : q ∈ Ball ℓ p0 ρ) (h1 : slope ℓ p = 0) (h2 : slope ℓ q = 0) : p = q := by
  by_contra hne
  have k1 := h.below_quarter hp hq
  have k2 := h.below_quarter hq hp
  have a := pow_pos (h.len_pos (sub_ne_zero.mpr (Ne.symm hne))) 2
  have b := sq_nonneg (len ℓ p0 (p - q))
  rw [h1] at k1; rw [h2] at k2
  simp only [zero_apply] at k1 k2
  linarith

/-- How far a flat point is, and how much higher. -/
lemma Near.flat_dist {ps : V} (hp : ps ∈ Ball ℓ p0 ρ) (h0 : slope ℓ ps = 0) :
    len ℓ p0 (ps - p0) ≤ 1.18 * len ℓ p0 s ∧ ℓ ps - ℓ p0 ≤ len ℓ p0 s ^ 2 / (2 * (1 - 2 * (Λ * len ℓ p0 s))) := by
  have d0 : 0 ≤ len ℓ p0 (ps - p0) := size_nonneg _
  have s0 : 0 ≤ len ℓ p0 s := size_nonneg _
  have ld := h.lam_dist hp
  have q14 : Λ * len ℓ p0 s ≤ 1 / 4 := by have := mul_le_mul_of_nonneg_left h.rho h.lam_nonneg; have := h.small; linarith
  have q0 := mul_nonneg h.lam_nonneg s0
  have sl := h.slope_step (ps - p0)
  have key : len ℓ p0 (ps - p0) ≤ len ℓ p0 s + Λ / 2 * len ℓ p0 (ps - p0) ^ 2 := by
    rcases d0.eq_or_lt with e | dp
    · rw [← e]; simpa using s0
    · have k := (abs_le.mp (h.slope_moves h.mid hp (ps - p0))).2
      have e : len ℓ p0 (ps - p0) ^ 2 = -bend ℓ p0 (ps - p0) (ps - p0) := size_sq h.product _
      rw [h0, zero_apply] at k
      have : len ℓ p0 (ps - p0) * len ℓ p0 (ps - p0) ≤ len ℓ p0 (ps - p0) * (len ℓ p0 s + Λ / 2 * len ℓ p0 (ps - p0) ^ 2) := by nlinarith
      exact le_of_mul_le_mul_left this dp
  set d := len ℓ p0 (ps - p0)
  set σ := len ℓ p0 s
  -- three rounds
  have r1 : d ≤ 4 / 3 * σ := by nlinarith
  have r2 : d ≤ 1.2 * σ := by
    have : Λ * d ≤ 1 / 3 := by have := mul_le_mul_of_nonneg_left r1 h.lam_nonneg; linarith
    nlinarith
  have ld2 : Λ * d ≤ 1.2 * (Λ * σ) := by have := mul_le_mul_of_nonneg_left r2 h.lam_nonneg; linarith
  have r3 : d ≤ 1.18 * σ := by nlinarith
  refine ⟨r3, ?_⟩
  have ld3 : Λ * d ≤ 2 * (Λ * σ) := by linarith
  have low := h.below_plane h.mid hp (κ := 1 - 2 * (Λ * σ)) fun t ht => by
    have m := h.seg h.mid hp ht.1 ht.2
    refine le_trans ?_ (h.bends_at m (ps - p0))
    refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
    have e : len ℓ p0 (p0 + t • (ps - p0) - p0) = t * d := by rw [add_sub_cancel_left, len, size_smul, abs_of_nonneg ht.1]; rfl
    rw [e]
    have : Λ * (t * d) ≤ Λ * d := mul_le_mul_of_nonneg_left (mul_le_of_le_one_left d0 ht.2) h.lam_nonneg
    linarith
  have m0 : 0 < 1 - 2 * (Λ * σ) := by linarith
  rw [le_div_iff₀ (by linarith)]
  change slope ℓ p0 (ps - p0) ≤ σ * d at sl
  change ℓ ps ≤ ℓ p0 + slope ℓ p0 (ps - p0) - (1 - 2 * (Λ * σ)) / 2 * d ^ 2 at low
  set κ := 1 - 2 * (Λ * σ)
  have : (ℓ ps - ℓ p0) * (2 * κ) ≤ (σ * d - κ / 2 * d ^ 2) * (2 * κ) := mul_le_mul_of_nonneg_right (by linarith) (by linarith)
  nlinarith [sq_nonneg (σ - κ * d)]

/-! ## (c) Newton's steps -/

/-- What is left after a step. -/
lemma Near.step_left {p ps σ : V} (hp : p ∈ Ball ℓ p0 ρ) (hps : ps ∈ Ball ℓ p0 ρ) (h0 : slope ℓ ps = 0) (hσ : StepAt ℓ p σ) :
    (1 - Λ * len ℓ p0 (p - p0)) * len ℓ p0 (p + σ - ps) ≤ Λ / 2 * len ℓ p0 (p - ps) ^ 2 := by
  set δ := p + σ - ps
  have k := (abs_le.mp (h.slope_moves hp hps δ)).2
  have e1 : slope ℓ p δ = -bend ℓ p σ δ := (hσ δ).symm
  have e2 : -bend ℓ p δ δ = -bend ℓ p σ δ - bend ℓ p (p - ps) δ := by
    have : δ = σ + (p - ps) := by simp only [δ]; abel
    have := congrArg (fun v => bend ℓ p v δ) this
    simp only [map_add, add_apply] at this
    linarith
  have e3 : bend ℓ p (ps - p) δ = -bend ℓ p (p - ps) δ := by rw [← neg_sub p ps, map_neg, neg_apply]
  have low := h.bends_at hp δ
  have e4 : len ℓ p0 (ps - p) = len ℓ p0 (p - ps) := size_sub_comm _ _
  have k' := (abs_le.mp (h.slope_moves hp hps δ)).1
  rw [h0, zero_apply, e1, e3, e4] at k k'
  rcases (size_nonneg (B := -bend ℓ p0) δ).eq_or_lt with e | dp
  · have : len ℓ p0 δ = 0 := e.symm
    rw [this, mul_zero]; exact mul_nonneg (div_nonneg h.lam_nonneg zero_le_two) (sq_nonneg _)
  · have dp : 0 < len ℓ p0 δ := dp
    have : len ℓ p0 δ * ((1 - Λ * len ℓ p0 (p - p0)) * len ℓ p0 δ) ≤ len ℓ p0 δ * (Λ / 2 * len ℓ p0 (p - ps) ^ 2) := by nlinarith
    exact le_of_mul_le_mul_left this dp

variable [FiniteDimensional ℝ V]

/-- At each point of the ball there is exactly one step of Newton. -/
lemma Near.has_step {p : V} (hp : p ∈ Ball ℓ p0 ρ) : ∃! σ, StepAt ℓ p σ := by
  let A : V →ₗ[ℝ] Module.Dual ℝ V := (ContinuousLinearMap.coeLM ℝ).comp (-bend ℓ p).toLinearMap
  have inj : Function.Injective A := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro v hv
    by_contra hne
    have a := h.bends_at hp v
    have b := pow_pos (h.len_pos hne) 2
    have c := h.lam_dist hp
    have e : -bend ℓ p v v = 0 := congrArg (fun f : Module.Dual ℝ V => f v) hv
    rw [e] at a; nlinarith
  have sur : Function.Surjective A := (LinearMap.injective_iff_surjective_of_finrank_eq_finrank (Subspace.dual_finrank_eq (K := ℝ) (V := V)).symm).mp inj
  obtain ⟨σ, hσ⟩ := sur (slope ℓ p).toLinearMap
  refine ⟨σ, fun w => congrArg (fun f : Module.Dual ℝ V => f w) hσ, fun σ' h' => inj ?_⟩
  rw [hσ]; ext w; exact h' w

lemma Near.newton_step {p : V} (hp : p ∈ Ball ℓ p0 ρ) : ∃ σ, StepAt ℓ p σ ∧ newton ℓ p = p + σ := by
  have hs := (h.has_step hp).exists
  exact ⟨hs.choose, hs.choose_spec, dite_eq_left hs⟩

lemma Near.norm_by_len : ∃ c, 0 < c ∧ ∀ v, c * ‖v‖ ≤ len ℓ p0 v := by
  have cont : Continuous fun v => len ℓ p0 v := by
    unfold len size; exact continuous_sqrt.comp (((-bend ℓ p0).continuous).clm_apply continuous_id)
  rcases subsingleton_or_nontrivial V with hs | hn
  · exact ⟨1, one_pos, fun v => by rw [Subsingleton.elim v 0, norm_zero, mul_zero]; exact size_nonneg _⟩
  · obtain ⟨e, he, hmin⟩ := (isCompact_sphere (0 : V) 1).exists_isMinOn (NormedSpace.sphere_nonempty.mpr zero_le_one) cont.continuousOn
    have e0 : e ≠ 0 := fun c => by rw [c] at he; simp at he
    refine ⟨len ℓ p0 e, h.len_pos e0, fun v => ?_⟩
    rcases eq_or_ne v 0 with rfl | z
    · rw [norm_zero, mul_zero]; exact size_nonneg _
    · have n0 := norm_pos_iff.mpr z
      have k := isMinOn_iff.mp hmin (‖v‖⁻¹ • v) (by rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ n0.ne'])
      rw [len, len, size_smul, abs_of_pos (inv_pos.mpr n0), le_inv_mul_iff₀ n0] at k
      rw [mul_comm]; exact k

/-- There is a point of the ball with the slope 0. -/
lemma Near.exists_flat : ∃ ps ∈ Ball ℓ p0 ρ, slope ℓ ps = 0 ∧ ∀ p ∈ Ball ℓ p0 ρ, ℓ p ≤ ℓ ps := by
  -- the ball is closed and bounded
  have cont : Continuous fun v => len ℓ p0 v := by
    unfold len size; exact continuous_sqrt.comp (((-bend ℓ p0).continuous).clm_apply continuous_id)
  have closed : IsClosed (Ball ℓ p0 ρ) := isClosed_le (cont.comp (continuous_id.sub continuous_const)) continuous_const
  have bdd : Bornology.IsBounded (Ball ℓ p0 ρ) := by
    obtain ⟨c, c0, hc⟩ := h.norm_by_len
    refine (Metric.isBounded_closedBall (x := p0) (r := ρ / c)).subset fun p hp => ?_
    rw [Metric.mem_closedBall, dist_eq_norm, le_div_iff₀ c0, mul_comm]
    exact (hc _).trans hp
  obtain ⟨ps, hps, top⟩ := (Metric.isCompact_of_isClosed_isBounded closed bdd).exists_isMaxOn ⟨p0, h.mid⟩ (h.smooth.continuousOn.mono fun p hp => h.ball p hp)
  refine ⟨ps, hps, ?_, fun p hp => isMaxOn_iff.mp top p hp⟩
  -- it is not on the edge
  have inside : len ℓ p0 (ps - p0) < ρ := by
    refine lt_of_le_of_ne hps fun e => ?_
    have cone := mem_posTangentConeAt_of_segment_subset (s := Ball ℓ p0 ρ) (x := ps) (y := p0 - ps) (by rw [add_sub_cancel]; exact h.concave.1.segment_subset hps h.mid)
    have up := IsLocalMaxOn.hasFDerivWithinAt_nonpos top.isLocalMaxOn ((slopes_at h.opn h.smooth (h.ball ps hps)).1.hasFDerivWithinAt) cone
    have k := (abs_le.mp (h.slope_moves h.mid hps (ps - p0))).2
    have e1 : len ℓ p0 (ps - p0) ^ 2 = -bend ℓ p0 (ps - p0) (ps - p0) := size_sq h.product _
    have sl := h.slope_step (ps - p0)
    rw [← neg_sub ps p0, map_neg] at up
    rw [e] at k e1 sl
    have a := h.rho; have b := h.small; have c := h.rho_pos
    have k1 : len ℓ p0 s * ρ ≤ ρ / 2 * ρ := mul_le_mul_of_nonneg_right (by linarith) c.le
    have k2 : Λ / 2 * ρ ^ 2 * ρ ≤ 1 / 4 * ρ ^ 2 := by have := mul_le_mul_of_nonneg_right b (sq_nonneg ρ); linarith
    have := pow_pos c 2
    nlinarith
  have loc : IsLocalMax ℓ ps := by
    have o : IsOpen {p | len ℓ p0 (p - p0) < ρ} := isOpen_lt (cont.comp (continuous_id.sub continuous_const)) continuous_const
    filter_upwards [o.mem_nhds inside] with p hp using isMaxOn_iff.mp top p (le_of_lt hp)
  exact loc.fderiv_eq_zero

/-- **Theorem 1** of weibull_direct_any.rst. The function `ℓ` has continuous third slopes on the open set `D`, which holds the ball `|p - p0| ≤ ρ`; `s` is Newton's step at `p0`, `ρ ≥ 2 |s|`, the third slope along `v` three times is at most
`Λ |v| ^ 3` in the ball, and `Λ ρ ≤ 1 / 2`. Then

* (a) exactly one point `ps` of the ball has the slope 0, it is a peak and the highest of the ball, and `ℓ` is strictly concave in the ball;
* (b) `|ps - p0| ≤ 1.18 |s|`, and `ℓ ps - ℓ p0 ≤ |s| ^ 2 / (2 (1 - 2 q)) ≤ |s| ^ 2`, `q = Λ |s|`;
* (c) Newton's steps from `p0` stay in the ball and go to `ps`; with `e i = Λ |p i - ps|`: `e 0 ≤ 0.295`, `e 1 ≤ e 0 ^ 2 / 2`, `e (i + 1) ≤ 0.76 e i ^ 2` after that, and the page's numbers for `e 1` to `e 5`. -/
theorem weibullAny_near_enough : ∃ ps ∈ Ball ℓ p0 ρ, (slope ℓ ps = 0 ∧ (∀ p ∈ Ball ℓ p0 ρ, slope ℓ p = 0 → p = ps) ∧ IsLocalMax ℓ ps ∧ (∀ p ∈ Ball ℓ p0 ρ, ℓ p ≤ ℓ ps) ∧ StrictConcaveOn ℝ (Ball ℓ p0 ρ) ℓ) ∧
    (len ℓ p0 (ps - p0) ≤ 1.18 * len ℓ p0 s ∧ ℓ ps - ℓ p0 ≤ len ℓ p0 s ^ 2 / (2 * (1 - 2 * (Λ * len ℓ p0 s))) ∧ len ℓ p0 s ^ 2 / (2 * (1 - 2 * (Λ * len ℓ p0 s))) ≤ len ℓ p0 s ^ 2) ∧
    (∀ i, (newton ℓ)^[i] p0 ∈ Ball ℓ p0 ρ) ∧ Tendsto (fun i => (newton ℓ)^[i] p0) atTop (𝓝 ps) ∧
    ∀ e : ℕ → ℝ, (∀ i, e i = Λ * len ℓ p0 ((newton ℓ)^[i] p0 - ps)) → e 0 ≤ 0.295 ∧ e 1 ≤ e 0 ^ 2 / 2 ∧ (∀ i ≥ 1, e (i + 1) ≤ 0.76 * e i ^ 2) ∧
      e 1 ≤ 0.044 ∧ e 2 ≤ 0.0015 ∧ e 3 ≤ 1.8e-6 ∧ e 4 ≤ 2.5e-12 ∧ e 5 ≤ 5e-24 := by
  obtain ⟨ps, hps, h0, top⟩ := h.exists_flat
  obtain ⟨b1, b2⟩ := h.flat_dist hps h0
  have s0 : 0 ≤ len ℓ p0 s := size_nonneg _
  have q14 : Λ * len ℓ p0 s ≤ 1 / 4 := by have := mul_le_mul_of_nonneg_left h.rho h.lam_nonneg; have := h.small; linarith
  have q0 := mul_nonneg h.lam_nonneg s0
  have cont : Continuous fun v => len ℓ p0 v := by
    unfold len size; exact continuous_sqrt.comp (((-bend ℓ p0).continuous).clm_apply continuous_id)
  have inside : len ℓ p0 (ps - p0) < ρ := by
    rcases s0.eq_or_lt with e | sp
    · rw [← e, mul_zero] at b1; exact b1.trans_lt h.rho_pos
    · have := h.rho; linarith
  have loc : IsLocalMax ℓ ps := by
    have o : IsOpen {p | len ℓ p0 (p - p0) < ρ} := isOpen_lt (cont.comp (continuous_id.sub continuous_const)) continuous_const
    filter_upwards [o.mem_nhds inside] with p hp using top p (le_of_lt hp)
  set x : ℕ → V := fun i => (newton ℓ)^[i] p0 with hx
  have next : ∀ i, x (i + 1) = newton ℓ (x i) := fun i => Function.iterate_succ_apply' _ _ _
  set σ := len ℓ p0 s with hσ
  -- one step from a point of the ball
  have one : ∀ i, x i ∈ Ball ℓ p0 ρ → (1 - Λ * len ℓ p0 (x i - p0)) * len ℓ p0 (x (i + 1) - ps) ≤ Λ / 2 * len ℓ p0 (x i - ps) ^ 2 := fun i hi => by
    obtain ⟨τ, h1, h2⟩ := h.newton_step hi
    rw [next, h2]; exact h.step_left hi hps h0 h1
  have x0 : x 0 = p0 := rfl
  have d0 : len ℓ p0 (x 0 - ps) ≤ 1.18 * σ := by rw [x0, len, size_sub_comm]; exact b1
  have far : ∀ i, len ℓ p0 (x i - p0) ≤ len ℓ p0 (x i - ps) + 1.18 * σ := fun i => by
    have := size_add_le h.product (x i - ps) (ps - p0)
    rw [sub_add_sub_cancel] at this
    exact this.trans (add_le_add le_rfl b1)
  have n0 : ∀ v, 0 ≤ len ℓ p0 v := fun v => size_nonneg v
  have d1 : len ℓ p0 (x 1 - ps) ≤ Λ / 2 * len ℓ p0 (x 0 - ps) ^ 2 := by
    have := one 0 h.mid
    have z : len ℓ p0 (x 0 - p0) = 0 := by rw [x0, sub_self, len, size_zero]
    rwa [z, mul_zero, sub_zero, one_mul] at this
  have d1' : len ℓ p0 (x 1 - ps) ≤ 0.18 * σ := by
    have k : len ℓ p0 (x 0 - ps) ^ 2 ≤ (1.18 * σ) ^ 2 := pow_le_pow_left₀ (n0 _) d0 2
    have k2 := mul_le_mul_of_nonneg_left k (div_nonneg h.lam_nonneg zero_le_two)
    nlinarith
  -- all later ones
  have all : ∀ i, 1 ≤ i → len ℓ p0 (x i - ps) ≤ 0.18 * σ ∧ Λ * len ℓ p0 (x i - p0) ≤ 0.34 ∧ x i ∈ Ball ℓ p0 ρ ∧ len ℓ p0 (x (i + 1) - ps) ≤ 0.76 * Λ * len ℓ p0 (x i - ps) ^ 2 := by
    have main : ∀ i, len ℓ p0 (x i - ps) ≤ 0.18 * σ → Λ * len ℓ p0 (x i - p0) ≤ 0.34 ∧ x i ∈ Ball ℓ p0 ρ ∧ len ℓ p0 (x (i + 1) - ps) ≤ 0.76 * Λ * len ℓ p0 (x i - ps) ^ 2 := fun i hi => by
      have f := far i
      have m : x i ∈ Ball ℓ p0 ρ := by show len ℓ p0 (x i - p0) ≤ ρ; have := h.rho; linarith
      have g : Λ * len ℓ p0 (x i - p0) ≤ 0.34 := by
        have := mul_le_mul_of_nonneg_left (show len ℓ p0 (x i - p0) ≤ 1.36 * σ by linarith) h.lam_nonneg; linarith
      refine ⟨g, m, ?_⟩
      have k := one i m
      have k2 : 0.66 * len ℓ p0 (x (i + 1) - ps) ≤ (1 - Λ * len ℓ p0 (x i - p0)) * len ℓ p0 (x (i + 1) - ps) := mul_le_mul_of_nonneg_right (by linarith) (n0 _)
      have := mul_nonneg h.lam_nonneg (sq_nonneg (len ℓ p0 (x i - ps)))
      linarith
    intro i hi
    induction i, hi using Nat.le_induction with
    | base => exact ⟨d1', main 1 d1'⟩
    | succ i hi ih =>
      obtain ⟨i1, i2, i3, i4⟩ := ih
      have : len ℓ p0 (x (i + 1) - ps) ≤ 0.18 * σ := by
        have k : Λ * len ℓ p0 (x i - ps) ≤ 0.18 * (Λ * σ) := by have := mul_le_mul_of_nonneg_left i1 h.lam_nonneg; linarith
        have : 0.76 * Λ * len ℓ p0 (x i - ps) ^ 2 = 0.76 * (Λ * len ℓ p0 (x i - ps)) * len ℓ p0 (x i - ps) := by ring
        have := mul_le_mul_of_nonneg_right (show 0.76 * (Λ * len ℓ p0 (x i - ps)) ≤ 1 by linarith) (n0 (x i - ps))
        linarith
      exact ⟨this, main _ this⟩
  refine ⟨ps, hps, ⟨h0, fun p hp hf => h.one_flat hp hps hf h0, loc, top, h.concave⟩, ⟨b1, b2, ?_⟩, fun i => ?_, ?_, fun e he => ?_⟩
  · refine div_le_self (sq_nonneg _) (by linarith)
  · rcases Nat.eq_zero_or_pos i with rfl | hi
    · exact h.mid
    · exact (all i hi).2.2.1
  · -- the distances go to 0
    have geo : ∀ i, len ℓ p0 (x (i + 1) - ps) ≤ 0.18 * σ * (1 / 2) ^ i := fun i => by
      induction i with
      | zero => simpa using d1'
      | succ i ih =>
        obtain ⟨i1, i2, i3, i4⟩ := all (i + 1) (by omega)
        have k : Λ * len ℓ p0 (x (i + 1) - ps) ≤ 0.18 * (Λ * σ) := by have := mul_le_mul_of_nonneg_left i1 h.lam_nonneg; linarith
        have e1 : 0.76 * Λ * len ℓ p0 (x (i + 1) - ps) ^ 2 = 0.76 * (Λ * len ℓ p0 (x (i + 1) - ps)) * len ℓ p0 (x (i + 1) - ps) := by ring
        have := mul_le_mul_of_nonneg_right (show 0.76 * (Λ * len ℓ p0 (x (i + 1) - ps)) ≤ 1 / 2 by linarith) (n0 (x (i + 1) - ps))
        rw [pow_succ]; linarith
    have lim : Tendsto (fun i => len ℓ p0 (x (i + 1) - ps)) atTop (𝓝 0) := by
      have g : Tendsto (fun i : ℕ => 0.18 * σ * (1 / 2 : ℝ) ^ i) atTop (𝓝 (0.18 * σ * 0)) := (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)).const_mul _
      rw [mul_zero] at g
      exact squeeze_zero (fun i => n0 _) geo g
    obtain ⟨c, c0, hc⟩ := h.norm_by_len
    refine (tendsto_add_atTop_iff_nat 1).mp (tendsto_iff_norm_sub_tendsto_zero.mpr ?_)
    refine squeeze_zero (fun i => norm_nonneg _) (fun i => ?_) (by simpa using lim.div_const c)
    rw [le_div_iff₀ c0, mul_comm]; exact hc _
  · have e0 : e 0 ≤ 0.295 := by rw [he]; have := mul_le_mul_of_nonneg_left d0 h.lam_nonneg; exact this.trans (by linarith)
    have en : ∀ i, 0 ≤ e i := fun i => by rw [he]; exact mul_nonneg h.lam_nonneg (n0 _)
    have e1 : e 1 ≤ e 0 ^ 2 / 2 := by
      rw [he, he]; have := mul_le_mul_of_nonneg_left d1 h.lam_nonneg; exact this.trans (le_of_eq (by ring))
    have e2 : ∀ i ≥ 1, e (i + 1) ≤ 0.76 * e i ^ 2 := fun i hi => by
      rw [he, he]; have := mul_le_mul_of_nonneg_left (all i hi).2.2.2 h.lam_nonneg; exact this.trans (le_of_eq (by ring))
    have f1 : e 1 ≤ 0.0436 := e1.trans (by have := pow_le_pow_left₀ (en 0) e0 2; norm_num at this ⊢; linarith)
    have f2 : e 2 ≤ 0.00145 := (e2 1 le_rfl).trans (by have := pow_le_pow_left₀ (en 1) f1 2; norm_num at this ⊢; linarith)
    have f3 : e 3 ≤ 1.6e-6 := (e2 2 (by norm_num)).trans (by have := pow_le_pow_left₀ (en 2) f2 2; norm_num at this ⊢; linarith)
    have f4 : e 4 ≤ 2e-12 := (e2 3 (by norm_num)).trans (by have := pow_le_pow_left₀ (en 3) f3 2; norm_num at this ⊢; linarith)
    have f5 : e 5 ≤ 4e-24 := (e2 4 (by norm_num)).trans (by have := pow_le_pow_left₀ (en 4) f4 2; norm_num at this ⊢; linarith)
    exact ⟨e0, e1, e2, f1.trans (by norm_num), f2.trans (by norm_num), f3.trans (by norm_num), f4.trans (by norm_num), f5.trans (by norm_num)⟩
end

end Surpyval.WeibullAnyNewton

#print axioms Surpyval.WeibullAnyNewton.weibullAny_near_enough
