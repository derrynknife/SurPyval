import SurpyvalProofs.MeasureOffsetMomentsSpreads

/-!
# One window: the order of the skewness

Theorem 7 of `docs/proofs/moments_offset_windows.rst`. The window is `(a, b]`, and the start and the end can be infinite. Two laws given it have the same mean and mean square.

* `cube_order_before` (part 1): two Weibulls with offsets `γ₁ < γ₂ ≤ a` have the shapes `β₁ > β₂ > 1` and the first the lower mean cube, or `β₁ < β₂ < 1` and the first the higher.
* `cube_order_after` (part 2): with `γ₁ < γ₂` and `γ₂ > a` the first has the lower mean cube, but for `β₁ < β₂ < 1`.
* `cube_order_gumbel` (part 3): a Weibull with an offset has a higher mean cube than a Gumbel. That the two laws are not the same is proven and not asked for.

`skew_by_cube`: with the same mean and variance the order of the mean cubes is that of the skewness.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsCubes

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsWindow MeasureOffsetMomentsDensity
  MeasureOffsetMomentsOthers MeasureOffsetMomentsSpreads

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Functions that go up through 0 once -/

/-- Once `f` is not below 0 it is above 0 from there on. -/
def Ups (f : ℝ → ℝ) (S : Set ℝ) : Prop := ∀ x ∈ S, ∀ y ∈ S, x < y → 0 ≤ f x → 0 < f y

lemma Ups.turns {f : ℝ → ℝ} {S : Set ℝ} (h : Ups f S) : ¬TurnsFrom 1 2 f S := fun t => by
  obtain ⟨x, hx, y, hy, hxy, h1, h2⟩ := two_points t
  have := h x hx y hy hxy (by linarith); linarith

/-- If the slope of `f` goes up through 0 once, but for a factor above 0, then `f` does not take turns at three points from below 0, and it is not 0 throughout. -/
lemma Ups.integral {f f' q g : ℝ → ℝ} {u : WithBot ℝ} {b : WithTop ℝ} (hd : ∀ x ∈ openWindow u b, HasDerivAt f (f' x) x) (hq : ∀ x ∈ openWindow u b, 0 < q x ∧ f' x = q x * g x) (h : Ups g
    (openWindow u b)) :
    ¬TurnsFrom (-1) 3 f (openWindow u b) ∧ ((openWindow u b).Nonempty → ∃ x ∈ openWindow u b, f x ≠ 0) := by
  constructor
  · intro t
    have s := slope_turns after_connected hd t
    rw [neg_neg] at s
    refine h.turns (s.congr_sign fun x hx τ k => ?_)
    obtain ⟨q1, q2⟩ := hq x hx
    rw [q2, show τ * (q x * g x) = τ * g x * q x by ring] at k
    exact pos_of_mul_pos_left k q1.le
  · intro hn
    obtain ⟨x, hx, y, hy, hxy⟩ := two_inside hn
    by_contra k
    push Not at k
    have z : ∀ x ∈ openWindow u b, g x = 0 := fun x hx => by
      obtain ⟨q1, q2⟩ := hq x hx
      have e : f' x = 0 := (hd x hx).unique ((hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq (by filter_upwards [after_open.mem_nhds hx] with y hy using k y hy))
      rw [e] at q2
      exact (mul_eq_zero.mp q2.symm).resolve_left q1.ne'
    have := h x hx y hy hxy (z x hx).ge
    rw [z y hy] at this; exact lt_irrefl _ this

/-- The other sign. -/
lemma turns_neg {σ : ℝ} {k : ℕ} {f g : ℝ → ℝ} {S : Set ℝ} (h : TurnsFrom σ k (fun x => f x - g x) S) : TurnsFrom (-σ) k (fun x => g x - f x) S := by
  obtain ⟨z, hz, h⟩ := h
  exact ⟨z, hz, fun i hi => ⟨(h i hi).1, by have := (h i hi).2; linarith⟩⟩

/-! ## The mean cube and the skewness -/

section Two

variable {w₁ r₁ w₂ r₂ : ℝ → ℝ} {u₁ a₁ a₂ : WithBot ℝ} {u₂ : ℝ} {b : WithTop ℝ}

/-- The third moment of two laws with the same first two. -/
lemma cube_order (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (hu : u₁ ≤ (u₂ : WithBot ℝ)) (hne : cdf (lawBy w₁ a₁ b) ≠ cdf (lawBy w₂ a₂ b))
    (e1 : momentBy w₁ 1 a₁ b = momentBy w₂ 1 a₂ b) (e2 : momentBy w₁ 2 a₁ b = momentBy w₂ 2 a₂ b) (hN : ¬TurnsFrom 1 3 (fun x => r₁ x - r₂ x) (openWindow u₂ b)) :
    momentBy w₁ 3 a₁ b < momentBy w₂ 3 a₂ b := by
  have := next_order F G hu (m := 2) (by norm_num) (fun k h1 h2 => by interval_cases k; exacts [e1, e2]) hne hN
  norm_num at this; exact this

/-- **With the same mean and mean square the law with the lower mean cube has the lower skewness**, and the variances are the same. -/
theorem skew_by_cube {u₂ : WithBot ℝ} (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) (e1 : momentBy w₁ 1 a₁ b = momentBy w₂ 1 a₂ b) (e2 : momentBy w₁ 2 a₁ b = momentBy w₂ 2 a₂ b) :
    skewOf (lawBy w₁ a₁ b) < skewOf (lawBy w₂ a₂ b) ↔ momentBy w₁ 3 a₁ b < momentBy w₂ 3 a₂ b := by
  have hv := F.var_pos
  rw [F.var, e1, e2] at hv
  rw [F.skew, G.skew, e1, e2, skewBy, skewBy, div_lt_div_iff_of_pos_right (pow_pos (sqrt_pos.mpr hv) 3)]
  constructor <;> intro h <;> linarith

/-- The mean and the mean square by the mean and the variance. -/
lemma squares_same {u₂ : WithBot ℝ} (F : Begins w₁ r₁ u₁ a₁ b) (G : Begins w₂ r₂ u₂ a₂ b) :
    (meanOf (lawBy w₁ a₁ b) = meanOf (lawBy w₂ a₂ b) ∧ varOf (lawBy w₁ a₁ b) = varOf (lawBy w₂ a₂ b)) ↔
      momentBy w₁ 1 a₁ b = momentBy w₂ 1 a₂ b ∧ momentBy w₁ 2 a₁ b = momentBy w₂ 2 a₂ b := by
  rw [F.mean, G.mean, F.var, G.var]
  constructor
  · rintro ⟨e1, e2⟩; rw [e1] at e2; exact ⟨e1, by linarith⟩
  · rintro ⟨e1, e2⟩; rw [e1, e2]; exact ⟨rfl, rfl⟩

end Two

section Weib

variable {γ₁ α₁ β₁ γ₂ α₂ β₂ : ℝ}

lemma after_late {γ : ℝ} {u : WithBot ℝ} {b : WithTop ℝ} (h : (γ : WithBot ℝ) ≤ u) : openWindow u b ⊆ Ioi γ := fun _ hx => WithBot.coe_lt_coe.mp (h.trans_lt hx.1)

/-- **Theorem 7, part 1**. Two Weibulls with offsets `γ₁ < γ₂` of no more than the start of the window, whose laws given it are not the same but have the same mean and mean square: the shapes are
`β₁ > β₂ > 1` and the mean cube of the first is the lower, or `β₁ < β₂ < 1` and it is the higher. The window can be without an end. -/
theorem cube_order_before {a : ℝ} {b : WithTop ℝ} (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ < γ₂) (ha : γ₂ ≤ a) (hb : (a : WithTop ℝ) < b)
    (e1 : momentGiven γ₁ α₁ β₁ 1 a b = momentGiven γ₂ α₂ β₂ 1 a b) (e2 : momentGiven γ₁ α₁ β₁ 2 a b = momentGiven γ₂ α₂ β₂ 2 a b) (hne : lawGiven γ₁ α₁ β₁ a b ≠ lawGiven γ₂ α₂ β₂ a b) :
    ((1 < β₂ ∧ β₂ < β₁) ∧ momentGiven γ₁ α₁ β₁ 3 a b < momentGiven γ₂ α₂ β₂ 3 a b) ∨ ((β₁ < β₂ ∧ β₂ < 1) ∧ momentGiven γ₂ α₂ β₂ 3 a b < momentGiven γ₁ α₁ β₁ 3 a b) := by
  have F := weibull_early hα₁ hβ₁ (hγ.le.trans ha) hb
  have G := weibull_early hα₂ hβ₂ ha hb
  have p1 : IsProbabilityMeasure (lawGiven γ₁ α₁ β₁ a b) := F.probability
  have p2 : IsProbabilityMeasure (lawGiven γ₂ α₂ β₂ a b) := G.probability
  have hne' : cdf (lawGiven γ₁ α₁ β₁ a b) ≠ cdf (lawGiven γ₂ α₂ β₂ a b) := fun q => hne (Measure.eq_of_cdf _ _ q)
  obtain ⟨n1, n2⟩ := N_three_turns (c₁ := α₁ ^ (-β₁)) hγ (rpow_pos_of_pos hα₂ (-β₂)) hβ₁ hβ₂
  have sub : openWindow (a : WithBot ℝ) b ⊆ Ioi γ₂ := after_late (WithBot.coe_le_coe.mpr ha)
  by_cases t : TurnsFrom 1 3 (N γ₁ (α₁ ^ (-β₁)) β₁ γ₂ (α₂ ^ (-β₂)) β₂) (openWindow a b)
  · have k := n2 (t.mono sub)
    refine Or.inr ⟨k, cube_order G F le_rfl hne'.symm e1.symm e2.symm fun q => ?_⟩
    have := n1 ((turns_neg q).mono sub); linarith [k.1, this.2]
  · have l := cube_order F G le_rfl hne' e1 e2 t
    refine Or.inl ⟨?_, l⟩
    by_contra k
    exact absurd l (not_lt.mpr (cube_order G F le_rfl hne'.symm e1.symm e2.symm fun q => k (n1 ((turns_neg q).mono sub))).le)

/-- **Theorem 7, part 2**. Two Weibulls with offsets `γ₁ < γ₂`, the second after the start of the window, with the same mean and mean square given it: but for `β₁ < β₂ < 1` the mean cube of the
first is the lower. The window can be without a start and without an end. -/
theorem cube_order_after {a : WithBot ℝ} {b : WithTop ℝ} (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (hγ : γ₁ < γ₂) (ha : a < (γ₂ : WithBot ℝ)) (hb : (γ₂ : WithTop ℝ) < b)
    (e1 : momentGiven γ₁ α₁ β₁ 1 a b = momentGiven γ₂ α₂ β₂ 1 a b) (e2 : momentGiven γ₁ α₁ β₁ 2 a b = momentGiven γ₂ α₂ β₂ 2 a b) (hs : ¬(β₁ < β₂ ∧ β₂ < 1)) :
    momentGiven γ₁ α₁ β₁ 3 a b < momentGiven γ₂ α₂ β₂ 3 a b := by
  have G := weibull_late hα₂ hβ₂ ha.le hb
  have F := weibull_begins hα₁ hβ₁ ⟨(WithTop.coe_lt_coe.mpr hγ).trans hb, (G.some.mono (after_sub G.from_start))⟩
  have u : max a (γ₁ : WithBot ℝ) < γ₂ := max_lt ha (WithBot.coe_lt_coe.mpr hγ)
  exact cube_order F G u.le (not_same_start F G u) e1 e2 fun t => hs ((N_three_turns hγ (rpow_pos_of_pos hα₂ (-β₂)) hβ₁ hβ₂).2 (t.mono (after_late le_rfl)))

end Weib

/-! ## The Gumbel -/

section Gumbel

variable {γ c β κ μ : ℝ}

/-- `Q` of the proof of Theorem 7, 3, at the age `x`. -/
noncomputable def gumbelQ (γ c β κ x : ℝ) : ℝ := (κ * (x - γ)) ^ 2 - (β - 1) * (1 + κ * (x - γ)) + c * β * (x - γ) ^ β * (κ * (x - γ) - (β - 1))

lemma gumbelQ_ups (hc : 0 < c) (hβ : 0 < β) (hκ : 0 < κ) : Ups (gumbelQ γ c β κ) (Ioi γ) := by
  intro x (hx : γ < x) y (hy : γ < y) hxy h
  have x0 := sub_pos.mpr hx
  have y0 := sub_pos.mpr hy
  have cb := mul_pos hc hβ
  have ex := mul_pos cb (rpow_pos_of_pos x0 β)
  have ey := mul_lt_mul_of_pos_left (rpow_lt_rpow x0.le (show x - γ < y - γ by linarith) hβ) cb
  have zx := mul_pos hκ x0
  have zy := mul_lt_mul_of_pos_left (show x - γ < y - γ by linarith) hκ
  unfold gumbelQ at h ⊢
  generalize κ * (x - γ) = z at *
  generalize κ * (y - γ) = z' at *
  generalize c * β * (x - γ) ^ β = e at *
  generalize c * β * (y - γ) ^ β = e' at *
  generalize β - 1 = p at *
  rcases le_or_gt p 0 with hp | hp
  · have : 0 ≤ -p * (1 + z') := mul_nonneg (by linarith) (by linarith)
    have : 0 < e' * (z' - p) := mul_pos (by linarith) (by linarith)
    nlinarith [sq_nonneg z']
  · have i : ∀ z e : ℝ, z ^ 2 - p * (1 + z) + e * (z - p) = -p + (z - p) * (z + e) := fun z e => by ring
    rw [i] at h ⊢
    have k : 0 < z - p := by
      by_contra q
      have := mul_nonpos_of_nonpos_of_nonneg (not_lt.mp q) (show 0 ≤ z + e by linarith)
      linarith
    have := mul_lt_mul'' (show z - p < z' - p by linarith) (show z + e < z' + e' by linarith) k.le (by linarith)
    linarith

/-- The slope of the log of the Weibull's density less that of the Gumbel's, times `e ^ (-κ (x - γ))`, and its slope. -/
lemma gumbel_even_slope {x : ℝ} (hx : γ < x) :
    HasDerivAt (fun x => (logSlope γ c β x - (κ - μ * κ * exp (κ * x))) * exp (-(κ * (x - γ)))) (exp (-(κ * (x - γ))) / (x - γ) ^ 2 * gumbelQ γ c β κ x) x := by
  have x0 := sub_pos.mpr hx
  have d := (hasDerivAt_id x).sub_const γ
  have d1 := (hasDerivAt_const x (β - 1)).div d x0.ne'
  have d2 := (d.rpow_const (p := β - 1) (Or.inl x0.ne')).const_mul (c * β)
  have d3 := ((((hasDerivAt_id x).const_mul κ).exp.const_mul (μ * κ)).const_sub κ)
  have d4 := (d.const_mul κ).neg.exp
  have := ((d1.sub d2).sub d3).mul d4
  refine this.congr_deriv ?_
  have e1 : (x - γ) ^ (β - 1) = (x - γ) ^ β / (x - γ) := rpow_sub_one x0.ne' β
  have e2 : (x - γ) ^ (β - 1 - 1) = (x - γ) ^ β / (x - γ) / (x - γ) := by rw [rpow_sub_one x0.ne', e1]
  simp only [id, Pi.sub_apply, Pi.neg_apply, Pi.div_apply, mul_one, one_mul, e1, e2, gumbelQ]
  generalize exp (κ * x) = E
  generalize exp (-(κ * (x - γ))) = E'
  generalize (x - γ) ^ β = P
  field_simp
  ring

/-- **Theorem 7, part 3**. A Weibull with an offset and a Gumbel, whose density goes as `e ^ (κ x - μ e ^ (κ x))`, that have the same mean and mean square given the window: the mean cube of the
Weibull is the higher. The window can be without a start and without an end. -/
theorem cube_order_gumbel {α : ℝ} {a : WithBot ℝ} {b : WithTop ℝ} (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hμ : 0 < μ) (h : Sees γ a b)
    (e1 : momentGiven γ α β 1 a b = momentBy (fun x => exp (κ * x - μ * exp (κ * x))) 1 a b) (e2 : momentGiven γ α β 2 a b = momentBy (fun x => exp (κ * x - μ * exp (κ * x))) 2 a b) :
    momentBy (fun x => exp (κ * x - μ * exp (κ * x))) 3 a b < momentGiven γ α β 3 a b := by
  have G := weibull_begins hα hβ h
  have c := rpow_pos_of_pos hα (-β)
  obtain ⟨s, hs⟩ : ∃ s : ℝ, max a (γ : WithBot ℝ) = s := ⟨_, (WithBot.coe_unbot _ ((WithBot.bot_lt_coe γ).trans_le (le_max_right _ _)).ne').symm⟩
  rw [hs] at G
  have sg : (γ : WithBot ℝ) ≤ s := hs ▸ le_max_right _ _
  have sa : a ≤ (s : WithBot ℝ) := hs ▸ le_max_left _ _
  have F := gumbel_begins hκ hμ (a := a) (b := b) (by obtain ⟨x, hx⟩ := G.some; exact ⟨x, sa.trans_lt hx.1, hx.2⟩)
  have sub : openWindow (s : WithBot ℝ) b ⊆ Ioi γ := after_late sg
  obtain ⟨t1, t2⟩ := Ups.integral (f := fun x => (logSlope γ (α ^ (-β)) β x - (κ - μ * κ * exp (κ * x))) * exp (-(κ * (x - γ)))) (u := s) (b := b)
    (fun x hx => gumbel_even_slope (sub hx)) (q := fun x => exp (-(κ * (x - γ))) / (x - γ) ^ 2) (g := gumbelQ γ (α ^ (-β)) β κ)
    (fun x hx => ⟨div_pos (exp_pos _) (pow_pos (sub_pos.mpr (sub hx)) 2), rfl⟩) fun x hx y hy => gumbelQ_ups c hβ hκ x (sub hx) y (sub hy)
  refine cube_order F G sa (not_same F G sa ?_) e1.symm e2.symm fun t => t1 ?_
  · obtain ⟨x, hx, k⟩ := t2 G.some
    exact ⟨x, hx, fun q => k (by rw [q, sub_self, zero_mul])⟩
  · refine (turns_neg t).congr_sign fun x hx τ k => ?_
    rw [← mul_assoc]; exact mul_pos k (exp_pos _)

end Gumbel

end Surpyval.MeasureOffsetMomentsCubes

#print axioms Surpyval.MeasureOffsetMomentsCubes.skew_by_cube
#print axioms Surpyval.MeasureOffsetMomentsCubes.cube_order_before
#print axioms Surpyval.MeasureOffsetMomentsCubes.cube_order_after
#print axioms Surpyval.MeasureOffsetMomentsCubes.cube_order_gumbel
