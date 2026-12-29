import SurpyvalProofs.FrailtyTaylorNumbers

/-!
# The numbers of Theorem 19a on a simplex

"The bounds on `B`" of `docs/proofs/frailty.rst`: over the simplex of its corners each number that the bound at a small
variance needs is found from the corners.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyInspected Surpyval.FrailtyTaylor Surpyval.FrailtyCumulants Surpyval.FrailtyTaylorNumbers

namespace Surpyval.FrailtyTaylorCorners

/-! ## The mean and the variance of an exponential variable below a number -/

/-- `Δ / (exp Δ - 1)`. -/
noncomputable def shareUp (x : ℝ) : ℝ := x / (exp x - 1)

lemma mean_one_eq {Δ : ℝ} (hΔ : 0 < Δ) : mean Δ 1 1 = 1 - shareUp Δ := by
  have h0 := part_pos hΔ 0 1
  have a := part_step (Δ := Δ) 0 1
  have b := part_zero (Δ := Δ) (u := 1)
  simp only [one_mul, Nat.cast_zero, zero_add, pow_one] at a b
  have e : exp (-Δ) * exp Δ = 1 := by rw [← exp_add]; simp
  have p : 0 < exp Δ - 1 := by linarith [add_one_lt_exp hΔ.ne']
  unfold mean shareUp
  rw [a, b]
  have q : 1 - exp (-Δ) ≠ 0 := by rw [← b]; exact h0.ne'
  field_simp
  nlinarith

lemma shareUp_deriv {x : ℝ} (hx : 0 < x) :
    HasDerivAt shareUp ((exp x - 1 - x * exp x) / (exp x - 1) ^ 2) x := by
  have p : exp x - 1 ≠ 0 := by have := add_one_lt_exp hx.ne'; linarith
  unfold shareUp
  exact ((hasDerivAt_id' x).fun_div ((hasDerivAt_exp x).sub_const 1) p).congr_deriv (by ring)

lemma shareUp_slope {x : ℝ} (hx : 0 < x) :
    -1 ≤ (exp x - 1 - x * exp x) / (exp x - 1) ^ 2 ∧ (exp x - 1 - x * exp x) / (exp x - 1) ^ 2 ≤ 0 := by
  have h1 := add_one_lt_exp hx.ne'
  have p : 0 < exp x - 1 := by linarith
  constructor
  · rw [le_div_iff₀ (by positivity)]
    nlinarith [exp_pos x]
  · refine div_nonpos_of_nonpos_of_nonneg ?_ (by positivity)
    have h2 := add_one_le_exp (-x)
    have e : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos x]

lemma shareUp_falls : AntitoneOn shareUp (Ioi 0) := by
  refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun x hx => (shareUp_deriv hx).continuousAt.continuousWithinAt) ?_ ?_
  · rw [interior_Ioi]; exact fun x hx => (shareUp_deriv hx).differentiableAt.differentiableWithinAt
  · rw [interior_Ioi]; exact fun x hx => by rw [(shareUp_deriv hx).deriv]; exact (shareUp_slope hx).2

lemma shareUp_rest_rises : MonotoneOn (fun x => x + shareUp x) (Ioi 0) := by
  have d (x : ℝ) (hx : 0 < x) := (hasDerivAt_id' x).fun_add (shareUp_deriv hx)
  refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun x hx => (d x hx).continuousAt.continuousWithinAt) ?_ ?_
  · rw [interior_Ioi]; exact fun x hx => (d x hx).differentiableAt.differentiableWithinAt
  · rw [interior_Ioi]; exact fun x hx => by rw [(d x hx).deriv]; linarith [(shareUp_slope hx).1]

/-- `E[τ]`, for `τ` exponential of mean 1 and known to lie between `A` and `B`, rises with both ends. -/
theorem mean_rises {A B A' B' : ℝ} (hA : A ≤ A') (hB : B ≤ B') (h : A < B) (h' : A' < B') :
    A + mean (B - A) 1 1 ≤ A' + mean (B' - A') 1 1 := by
  have h2 : A < B' := by linarith
  rw [mean_one_eq (sub_pos.mpr h), mean_one_eq (sub_pos.mpr h')]
  have s1 := shareUp_falls (show B - A ∈ Ioi 0 from sub_pos.mpr h) (show B' - A ∈ Ioi 0 from sub_pos.mpr h2) (by linarith)
  have s2 := shareUp_rest_rises (show B' - A' ∈ Ioi 0 from sub_pos.mpr h') (show B' - A ∈ Ioi 0 from sub_pos.mpr h2)
    (by linarith)
  simp only at s2
  linarith

/-- It is above `A`. -/
lemma mean_above {A Δ : ℝ} (hΔ : 0 < Δ) : A ≤ A + mean Δ 1 1 := by linarith [mean_pos (u := 1) hΔ 1]

lemma sinh_share {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) (hy : 0 < y) : y * sinh x ≤ x * sinh y := by
  have c : ConvexOn ℝ (Ici 0) sinh := by
    refine MonotoneOn.convexOn_of_deriv (convex_Ici 0) continuous_sinh.continuousOn
      differentiable_sinh.differentiableOn ?_
    rw [Real.deriv_sinh, interior_Ici]
    intro a ha b hb hab
    exact cosh_le_cosh.mpr (by rwa [abs_of_pos ha, abs_of_pos hb])
  have h := c.2 (show (0 : ℝ) ∈ Ici 0 by simp) (show y ∈ Ici 0 from hy.le) (show 0 ≤ (y - x) / y by
    have := sub_nonneg.mpr hxy; positivity) (show 0 ≤ x / y by positivity) (by field_simp; ring)
  simp only [smul_eq_mul, mul_zero, zero_add, sinh_zero] at h
  have e : x / y * y = x := by field_simp
  rw [e] at h
  calc y * sinh x ≤ y * (x / y * sinh y) := mul_le_mul_of_nonneg_left h hy.le
    _ = _ := by field_simp

lemma var_eq {Δ : ℝ} (hΔ : 0 < Δ) : cum₂ Δ 1 = 1 - (Δ / (2 * sinh (Δ / 2))) ^ 2 := by
  rw [cum₂_eq hΔ one_pos]
  have s : 0 < sinh (Δ / 2) := sinh_pos_iff.mpr (by linarith)
  have e : 1 - exp (-(1 * Δ)) = exp (-(Δ / 2)) * (2 * sinh (Δ / 2)) := by
    rw [sinh_eq, one_mul]
    have h1 : exp (-(Δ / 2)) * exp (Δ / 2) = 1 := by rw [← exp_add]; simp
    have h2 : exp (-(Δ / 2)) * exp (-(Δ / 2)) = exp (-Δ) := by rw [← exp_add]; congr 1; ring
    linear_combination h2 - h1
  have e2 : exp (-(1 * Δ)) = exp (-(Δ / 2)) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
  rw [e, e2]
  have := exp_pos (-(Δ / 2))
  field_simp

/-- `Var τ` depends on the distance of the ends alone, and rises with it. -/
theorem var_rises {Δ Δ' : ℝ} (hΔ : 0 < Δ) (h : Δ ≤ Δ') : cum₂ Δ 1 ≤ cum₂ Δ' 1 := by
  have h' : 0 < Δ' := by linarith
  rw [var_eq hΔ, var_eq h']
  have s : 0 < sinh (Δ / 2) := sinh_pos_iff.mpr (by linarith)
  have s' : 0 < sinh (Δ' / 2) := sinh_pos_iff.mpr (by linarith)
  have k := sinh_share (x := Δ / 2) (y := Δ' / 2) (by linarith) (by linarith) (by linarith)
  have : Δ' / (2 * sinh (Δ' / 2)) ≤ Δ / (2 * sinh (Δ / 2)) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  have := pow_le_pow_left₀ (by positivity) this 2
  linarith

/-! ## The corners -/

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq γ]

/-- A cumulative hazard is highest and lowest over the simplex at a corner. -/
theorem hazard_corner (P : Set (κ → ℝ)) {φ : κ → ℝ} (hφ : φ ∈ convexHull ℝ P) (y : κ → ℝ) (o : ℝ) :
    (∃ p ∈ P, exp (level φ y o) ≤ exp (level p y o)) ∧ ∃ p ∈ P, exp (level p y o) ≤ exp (level φ y o) := by
  have eq (x z : κ → ℝ) (a b : ℝ) (h : a + b = 1) : level (a • x + b • z) y o = a * level x y o + b * level z y o := by
    have := level_mean x z y o h 0 0
    simpa using this
  have cv : ConvexOn ℝ (convexHull ℝ P) fun φ => level φ y o :=
    ⟨convex_convexHull ℝ P, fun x _ z _ a b _ _ h => (eq x z a b h).le⟩
  have cc : ConcaveOn ℝ (convexHull ℝ P) fun φ => level φ y o :=
    ⟨convex_convexHull ℝ P, fun x _ z _ a b _ _ h => (eq x z a b h).ge⟩
  obtain ⟨p, hp, h1⟩ := cv.exists_ge_of_mem_convexHull (subset_convexHull ℝ P) hφ
  obtain ⟨q, hq, h2⟩ := cc.exists_le_of_mem_convexHull (subset_convexHull ℝ P) hφ
  exact ⟨⟨p, hp, exp_le_exp.mpr h1⟩, q, hq, exp_le_exp.mpr h2⟩

lemma range_convex (d : Inspected κ ι γ) : Convex ℝ d.range := by
  intro x hx y hy a b ha hb hab k hk
  have h1 := hx k hk
  have h2 := hy k hk
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rcases ha.eq_or_lt with rfl | h
  · have : b = 1 := by linarith
    subst this; simpa using h2
  · have := mul_pos h h1
    have := mul_nonneg hb h2.le
    linarith

/-- The likelihood of a group at a frailty of 1 is lowest over the simplex at a corner. -/
theorem lik_corner {d : Inspected κ ι γ} (hd : d.Legal) {P : Set (κ → ℝ)} (hP : P ⊆ d.range) {φ : κ → ℝ}
    (hφ : φ ∈ convexHull ℝ P) (g : γ) : ∃ p ∈ P, d.lik p g 1 ≤ d.lik φ g 1 := by
  have sub : convexHull ℝ P ⊆ d.range := convexHull_min hP (range_convex d)
  have pos {φ} (h : φ ∈ d.range) (i) : 0 < (d.unit i).lik φ 1 := (d.unit i).lik_pos (hd i) h one_pos
  have lpos {φ} (h : φ ∈ d.range) : 0 < d.lik φ g 1 := Finset.prod_pos fun i _ => pos h i
  have c : ConcaveOn ℝ (convexHull ℝ P) fun φ => log (d.lik φ g 1) := by
    refine ⟨convex_convexHull ℝ P, fun x hx y hy a b ha hb hab => ?_⟩
    have hx := sub hx
    have hy := sub hy
    simp only [smul_eq_mul]
    rcases ha.eq_or_lt with rfl | ha
    · have : b = 1 := by linarith
      subst this; simp
    rcases hb.eq_or_lt with rfl | hb
    · have : a = 1 := by linarith
      subst this; simp
    have hz : a • x + b • y ∈ d.range := range_convex d hx hy ha.le hb.le hab
    unfold Inspected.lik
    rw [log_prod fun i _ => (pos hx i).ne', log_prod fun i _ => (pos hy i).ne', log_prod fun i _ => (pos hz i).ne',
      Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have := Unit.log_lik_mean (hd i) hx hy ha hb hab 0 0
    simpa using this
  obtain ⟨p, hp, h⟩ := c.exists_le_of_mem_convexHull (subset_convexHull ℝ P) hφ
  exact ⟨p, hp, (log_le_log_iff (lpos (hP hp)) (lpos (sub hφ))).mp h⟩

/-! ## The second derivative -/

/-- What the code works out for a unit from the ends `A₀ ≤ A ≤ A₁` and `B₀ ≤ B ≤ B₁` of its hazards over the simplex:
bounds of `E[τ]`. For a failure and a running unit it is the hazard. -/
noncomputable def meanBelow (A₀ B₀ : ℝ) : Unit κ → ℝ
  | .between _ _ _ _ => if A₀ < B₀ then A₀ + mean (B₀ - A₀) 1 1 else A₀
  | .foundFailed _ _ => mean B₀ 1 1
  | _ => A₀

/-- The bound above. -/
noncomputable def meanAbove (A₁ B₁ : ℝ) : Unit κ → ℝ
  | .between _ _ _ _ => A₁ + mean (B₁ - A₁) 1 1
  | .foundFailed _ _ => mean B₁ 1 1
  | _ => A₁

/-- The bound of `Var τ` below. -/
noncomputable def varBelow (A₁ B₀ : ℝ) : Unit κ → ℝ
  | .between _ _ _ _ => if A₁ < B₀ then cum₂ (B₀ - A₁) 1 else 0
  | .foundFailed _ _ => cum₂ B₀ 1
  | _ => 0

/-- The bound of `Var τ` above. -/
noncomputable def varAbove (A₀ B₁ : ℝ) : Unit κ → ℝ
  | .between _ _ _ _ => cum₂ (B₁ - A₀) 1
  | .foundFailed _ _ => cum₂ B₁ 1
  | _ => 0

/-- The hazards of a unit lie between the numbers: at its first age (0 for a unit found failed at the first look, and
the only age of a failure and a running unit) and at its second. -/
def Within (φ : κ → ℝ) (A₀ A₁ B₀ B₁ : ℝ) (x : Unit κ) : Prop :=
  (A₀ ≤ first φ x ∧ first φ x ≤ A₁) ∧ match x with
    | .between _ _ yR oR => B₀ ≤ exp (level φ yR oR) ∧ exp (level φ yR oR) ≤ B₁ ∧ A₁ < B₁
    | .foundFailed yR oR => 0 < B₀ ∧ B₀ ≤ exp (level φ yR oR) ∧ exp (level φ yR oR) ≤ B₁
    | _ => True

/-- The mean and the variance of each unit's `τ` lie between these numbers. -/
theorem unit_within {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ : κ → ℝ} (hφ : φ ∈ S) {A₀ A₁ B₀ B₁ : ℝ}
    (h : Within φ A₀ A₁ B₀ B₁ x) :
    (meanBelow A₀ B₀ x ≤ cum φ x 1 1 ∧ cum φ x 1 1 ≤ meanAbove A₁ B₁ x) ∧
      varBelow A₁ B₀ x ≤ cum φ x 2 1 ∧ cum φ x 2 1 ≤ varAbove A₀ B₁ x := by
  obtain ⟨⟨h1, h2⟩, h3⟩ := h
  cases x with
  | failed y o => exact ⟨⟨h1, h2⟩, le_rfl, le_rfl⟩
  | running y o => exact ⟨⟨h1, h2⟩, le_rfl, le_rfl⟩
  | between yL oL yR oR =>
    obtain ⟨h3, h4, h5⟩ := h3
    have lt : exp (level φ yL oL) < exp (level φ yR oR) := exp_lt_exp.mpr (hx φ hφ)
    have g0 := sub_pos.mpr lt
    simp only [first] at h1 h2
    simp only [meanBelow, meanAbove, varBelow, varAbove, cum, gap]
    refine ⟨⟨?_, mean_rises h2 h4 lt h5⟩, ?_, var_rises g0 (by linarith)⟩
    · split_ifs with hc
      · exact mean_rises h1 h3 hc lt
      · exact h1.trans (mean_above g0)
    · split_ifs with hc
      · exact var_rises (sub_pos.mpr hc) (by linarith)
      · exact (cumulant_bounds g0 one_pos).2.1.1
  | foundFailed yR oR =>
    obtain ⟨h3, h4, h5⟩ := h3
    simp only [meanBelow, meanAbove, varBelow, varAbove, cum, gap]
    have p := exp_pos (level φ yR oR)
    have m1 := mean_rises (A := 0) (A' := 0) le_rfl h4 h3 p
    have m2 := mean_rises (A := 0) (A' := 0) le_rfl h5 p (p.trans_le h5)
    simp only [zero_add, sub_zero] at m1 m2
    exact ⟨⟨m1, m2⟩, var_rises h3 h4, var_rises p h5⟩

/-- A square between the squares of its bounds, as the code has them. -/
lemma square_within {l e h : ℝ} (h1 : l ≤ e) (h2 : e ≤ h) :
    (if 0 < l * h then min (l ^ 2) (h ^ 2) else 0) ≤ e ^ 2 ∧ e ^ 2 ≤ max (l ^ 2) (h ^ 2) := by
  constructor
  · split_ifs with hc
    · rcases pos_and_pos_or_neg_and_neg_of_mul_pos hc with ⟨a, _⟩ | ⟨_, b⟩
      · exact (min_le_left _ _).trans (by nlinarith)
      · exact (min_le_right _ _).trans (by nlinarith)
    · positivity
  · rcases le_total 0 e with a | a
    · exact le_max_of_le_right (by nlinarith)
    · exact le_max_of_le_left (by nlinarith)

/-- **The bounds on `B`** of `frailty.rst`, for the second derivative. Over parameters at which each unit's hazards lie
within its numbers, `m - ∑ E[τ]` lies between `low` and `high`, and `(m - ∑ E[τ])² - m + ∑ Var τ`, the second derivative
of a group's likelihood at a frailty of 1 over the likelihood (`slope_at_none`), between the two numbers of the code. -/
theorem second_within {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ)
    {A₀ A₁ B₀ B₁ : ι → ℝ} (h : ∀ i, Within φ (A₀ i) (A₁ i) (B₀ i) (B₁ i) (d.unit i)) :
    let m := ∑ i with d.group i = g, ended (d.unit i)
    let low := m - ∑ i with d.group i = g, meanAbove (A₁ i) (B₁ i) (d.unit i)
    let high := m - ∑ i with d.group i = g, meanBelow (A₀ i) (B₀ i) (d.unit i)
    let e := m - ∑ i with d.group i = g, cum φ (d.unit i) 1 1
    let v := ∑ i with d.group i = g, cum φ (d.unit i) 2 1
    (low ≤ e ∧ e ≤ high) ∧
      (if 0 < low * high then min (low ^ 2) (high ^ 2) else 0) - m +
          ∑ i with d.group i = g, varBelow (A₁ i) (B₀ i) (d.unit i) ≤ e ^ 2 - m + v ∧
      e ^ 2 - m + v ≤ max (low ^ 2) (high ^ 2) - m + ∑ i with d.group i = g, varAbove (A₀ i) (B₁ i) (d.unit i) := by
  intro m low high e v
  have u (i) := unit_within (hd i) hφ (h i)
  have h1 : low ≤ e := sub_le_sub_left (Finset.sum_le_sum fun i _ => (u i).1.2) m
  have h2 : e ≤ high := sub_le_sub_left (Finset.sum_le_sum fun i _ => (u i).1.1) m
  have v1 : ∑ i with d.group i = g, varBelow (A₁ i) (B₀ i) (d.unit i) ≤ v := Finset.sum_le_sum fun i _ => (u i).2.1
  have v2 : v ≤ ∑ i with d.group i = g, varAbove (A₀ i) (B₁ i) (d.unit i) := Finset.sum_le_sum fun i _ => (u i).2.2
  obtain ⟨s1, s2⟩ := square_within h1 h2
  exact ⟨⟨h1, h2⟩, by linarith, by linarith⟩

/-! ## The third derivative -/

/-- **The bounds on `B`**, the third derivative over the likelihood, at a frailty of 1: it is `s₁³ + 3 s₁ s₂ + s₃`, with
`s₁ = m - ∑ E[τ]`, `-m ≤ s₂ ≤ 0` and `|s₃| ≤ 2 m + ∑ Δ`, `Δ` the hazard between a unit's two looks. So with
`|s₁| ≤ s` its size is at most `s³ + 3 s m + 2 m + ∑ Δ`. -/
theorem third_within {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {s : ℝ} :
    let m := ∑ i with d.group i = g, ended (d.unit i)
    let s₁ := m - ∑ i with d.group i = g, cum φ (d.unit i) 1 1
    ∃ s₂ s₃, iteratedDeriv 3 (d.lik φ g) 1 = d.lik φ g 1 * (s₁ ^ 3 + 3 * s₁ * s₂ + s₃) ∧ (-m ≤ s₂ ∧ s₂ ≤ 0) ∧
      |s₃| ≤ 2 * m + ∑ i with d.group i = g, gap φ (d.unit i) ∧
      (|s₁| ≤ s → |iteratedDeriv 3 (d.lik φ g) 1| ≤
        d.lik φ g 1 * (s ^ 3 + 3 * s * m + (2 * m + ∑ i with d.group i = g, gap φ (d.unit i)))) := by
  intro m s₁
  have L := group_logs hd hφ g
  have k := (L.derivs 1 (mem_Ioi.mpr one_pos)).2.2.1
  have pos := L.pos 1 (mem_Ioi.mpr one_pos)
  have b (i) := cum_bounds (hd i) hφ one_pos
  have c (i) := dlog_cum φ (d.unit i) 1
  have e1 (i) : ended (d.unit i) = 0 ∨ ended (d.unit i) = 1 := by cases d.unit i <;> simp [ended]
  have run (i) (h : ended (d.unit i) = 0) : cum φ (d.unit i) 2 1 = 0 := by
    revert h; cases d.unit i <;> simp [ended, cum]
  have gp (i) : 0 ≤ gap φ (d.unit i) := by
    have := (hd i)
    revert this
    cases d.unit i with
    | between yL oL yR oR => intro h; exact sub_nonneg.mpr (exp_le_exp.mpr (h φ hφ).le)
    | foundFailed yR oR => intro _; exact (exp_pos _).le
    | failed y o => intro _; exact le_rfl
    | running y o => intro _; exact le_rfl
  have es : ∑ i with d.group i = g, dlog φ (d.unit i) 1 1 = s₁ := by
    simp only [fun i => (c i).1, div_one, Finset.sum_sub_distrib]; rfl
  have l2 : -m ≤ ∑ i with d.group i = g, dlog φ (d.unit i) 2 1 := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [(c i).2.1]; norm_num; exact (b i).2.1.1
  have u2 : ∑ i with d.group i = g, dlog φ (d.unit i) 2 1 ≤ 0 := by
    refine Finset.sum_nonpos fun i _ => ?_
    rw [(c i).2.1]; norm_num
    rcases e1 i with h | h
    · rw [run i h, h]
    · rw [h]; have := (b i).2.1.2.trans (min_le_left _ _); norm_num at this; exact this
  have u3 : |∑ i with d.group i = g, dlog φ (d.unit i) 3 1| ≤ 2 * m + ∑ i with d.group i = g, gap φ (d.unit i) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [(c i).2.2.1]
    have h1 := (b i).2.2.1.trans (min_le_left _ _)
    have h2 := (b i).2.1.2.trans (min_le_left _ _)
    norm_num at h2 ⊢
    have h3 : gap φ (d.unit i) * cum φ (d.unit i) 2 1 ≤ gap φ (d.unit i) := mul_le_of_le_one_right (gp i) h2
    have h4 : 0 ≤ ended (d.unit i) := by rcases e1 i with h | h <;> rw [h] <;> norm_num
    refine (abs_sub _ _).trans ?_
    rw [abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * ended (d.unit i))]
    linarith
  refine ⟨_, _, by rw [← es]; exact k, ⟨l2, u2⟩, u3, fun hs => ?_⟩
  rw [k, es, abs_mul, abs_of_pos pos]
  refine mul_le_mul_of_nonneg_left ?_ pos.le
  have m0 : 0 ≤ m := by linarith
  have s0 : 0 ≤ s := (abs_nonneg _).trans hs
  refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ?_ ?_)) u3)
  · rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) hs 3
  · rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
    have : |∑ i with d.group i = g, dlog φ (d.unit i) 2 1| ≤ m := abs_le.mpr ⟨l2, by linarith⟩
    exact mul_le_mul (by linarith) this (abs_nonneg _) (by positivity)

#print axioms mean_rises
#print axioms var_rises
#print axioms hazard_corner
#print axioms lik_corner
#print axioms second_within
#print axioms third_within

end Surpyval.FrailtyTaylorCorners
