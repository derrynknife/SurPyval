import SurpyvalProofs.OneCurvePH
import SurpyvalProofs.NoWindows
import SurpyvalProofs.LateEntry

/-!
# Weibull regressions with one peak at most

`WeibullPH` with any number of covariates. Two kinds of data:

* every row is a failure at a known age or a unit still running, no window has an end, and each unit may have come
  under watch at an age of its own; the covariates have full rank (`FullRank`);
* no unit has a window, and the rows are of any kind; then the covariates have full rank and some failure has a known
  age, or the ends of the ranges tell the coefficients and the shape apart (`RankOfEnds`).

For both the log-likelihood is strictly concave in suitable parameters, all at once. So a top is higher than
every other regression, two tops are the same point, and so is every point at which all slopes are 0
(`ph_one_top_followed`, `ph_top_is_best_followed`, `ph_flat_is_best_followed`, and the same with `no_windows`).
These are Theorem 10 (a) and (c) of `docs/proofs/truncated_regressions.rst` for the Weibull. That there is a top is not said.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-! ## What is said of a point, and of the covariates -/

/-- A *top*: near it, in all the parameters at once, no point is higher. -/
def IsPHTop (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (alpha, beta, gamma),
    phLogLik rows q.1 q.2.1 q.2.2 ≤ phLogLik rows alpha beta gamma

/-- A *flat point*: all the slopes of the log-likelihood are 0 there. -/
def IsPHFlat (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ HasFDerivAt (fun q : ℝ × ℝ × (Fin p → ℝ) => phLogLik rows q.1 q.2.1 q.2.2)
    (0 : ℝ × ℝ × (Fin p → ℝ) →L[ℝ] ℝ) (alpha, beta, gamma)

/-- *Strictly the best*: every other regression is lower. -/
def IsPHStrictlyBest (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : Prop :=
  ∀ a b g, 0 < a → 0 < b → (a, b, g) ≠ (alpha, beta, gamma) →
    phLogLik rows a b g < phLogLik rows alpha beta gamma

/-- As `FullRank`, with the log of the age as one more covariate, at every end above 0 of what is known of a unit. -/
def RankOfEnds (rows : List (PHRow p)) : Prop :=
  ∀ (c : ℝ) (kappa : Fin p → ℝ) (d : ℝ),
    (∀ r ∈ rows, ∀ e, r.row.HasEnd e → c + kappa ⬝ᵥ r.z + d * log e = 0) → c = 0 ∧ kappa = 0 ∧ d = 0

/-! ## Strictly concave functions -/

section general
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Where all slopes of a strictly concave function are 0, it is higher than everywhere else. -/
lemma flat_highest {S : Set E} {f : E → ℝ} (hf : StrictConcaveOn ℝ S f) {x y : E} (hx : x ∈ S)
    (hy : y ∈ S) (hd : HasFDerivAt f (0 : E →L[ℝ] ℝ) x) (hne : y ≠ x) : f y < f x := by
  by_contra hc
  have hc : f x ≤ f y := not_lt.mp hc
  -- halfway it is higher, so it rises from `x` on
  set m := (1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y with hm
  have h1 : f x < f m := by
    have := hf.2 hx hy hne.symm (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 1 / 2 by norm_num)
      (by norm_num)
    simp only [smul_eq_mul] at this
    linarith
  have hmS : m ∈ S := hf.1 hx hy (by norm_num) (by norm_num) (by norm_num)
  have hline : HasDerivAt (fun t : ℝ => x + t • (m - x)) (m - x) 0 := by
    simpa using ((hasDerivAt_id (0:ℝ)).smul_const (m - x)).const_add x
  have hd' : HasFDerivAt f (0 : E →L[ℝ] ℝ) (x + (0:ℝ) • (m - x)) := by simpa using hd
  have h2 : HasDerivAt (fun t : ℝ => f (x + t • (m - x))) 0 0 := by
    have k := hd'.comp_hasDerivAt (0:ℝ) hline
    exact k
  have h3 := (hasDerivAt_iff_tendsto_slope_zero.mp h2).eventually_lt_const (sub_pos.mpr h1)
  have h4 : ∀ᶠ t in 𝓝[>] (0:ℝ), t⁻¹ • (f (x + (0 + t) • (m - x)) - f (x + (0:ℝ) • (m - x))) <
      f m - f x := h3.filter_mono (nhdsWithin_mono _ fun t ht => (ne_of_gt ht))
  have h5 : ∀ᶠ t in 𝓝[>] (0:ℝ), t < 1 :=
    (eventually_lt_nhds one_pos).filter_mono nhdsWithin_le_nhds
  obtain ⟨t, ⟨h6, h7⟩, ht⟩ := ((h4.and h5).and (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
  have ht : 0 < t := ht
  have h8 := hf.concaveOn.2 hx hmS (sub_nonneg.mpr h7.le) ht.le (sub_add_cancel 1 t)
  have e : (1 - t) • x + t • m = x + t • (m - x) := by
    rw [sub_smul, smul_sub, one_smul]; abel
  rw [e] at h8
  simp only [smul_eq_mul] at h8
  rw [zero_add, zero_smul, add_zero, smul_eq_mul, inv_mul_lt_iff₀ ht] at h6
  linarith

end general

/-- A sum over the rows is strictly concave if each row is concave and any two points are told apart by one. -/
lemma strict_of_rows {E : Type*} [AddCommGroup E] [Module ℝ E] {S : Set E} (hS : Convex ℝ S)
    {rows : List (PHRow p)} {F : PHRow p → E → ℝ}
    (weak : ∀ r ∈ rows, ∀ x ∈ S, ∀ y ∈ S, ∀ a b : ℝ, 0 < a → 0 < b → a + b = 1 →
      a * F r x + b * F r y ≤ F r (a • x + b • y))
    (strict : ∀ x ∈ S, ∀ y ∈ S, x ≠ y → ∃ r ∈ rows, ∀ a b : ℝ, 0 < a → 0 < b → a + b = 1 →
      a * F r x + b * F r y < F r (a • x + b • y)) :
    StrictConcaveOn ℝ S (fun e => (rows.map fun r => F r e).sum) := by
  refine ⟨hS, fun x hx y hy hne a b ha hb hab => ?_⟩
  obtain ⟨r, hr, hlt⟩ := strict x hx y hy hne
  have k := List.sum_lt_sum (l := rows) (fun r => a * F r x + b * F r y) (fun r => F r (a • x + b • y))
    (fun r hr => weak r hr x hx y hy a b ha hb hab) ⟨r, hr, hlt a b ha hb hab⟩
  rwa [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_left] at k

/-! ## From a chart back to the scale, the shape and the coefficients -/

/-- A chart: `A (b, c)` is the scale at the shape `b` and a number `c`, and `C` undoes it. -/
structure Chart (A : ℝ × ℝ → ℝ) (C : ℝ → ℝ → ℝ) : Prop where
  pos : ∀ q : ℝ × ℝ, 0 < q.1 → 0 < A q
  smooth : ∀ q : ℝ × ℝ, 0 < q.1 → DifferentiableAt ℝ A q
  undo : ∀ a b, 0 < a → 0 < b → A (b, C a b) = a

section chart
variable {A : ℝ × ℝ → ℝ} {C : ℝ → ℝ → ℝ} (hA : Chart A C) {rows : List (PHRow p)}
  (hc : StrictConcaveOn ℝ {e : ℝ × ℝ × (Fin p → ℝ) | 0 < e.1}
    (fun e => phLogLik rows (A (e.1, e.2.1)) e.1 e.2.2))
include hA hc

omit hc in
/-- the parameters at a point of the chart -/
lemma chart_smooth {b c : ℝ} (g : Fin p → ℝ) (hb : 0 < b) :
    DifferentiableAt ℝ (fun e : ℝ × ℝ × (Fin p → ℝ) => (A (e.1, e.2.1), e.1, e.2.2)) (b, c, g) := by
  have h1 : DifferentiableAt ℝ (fun e : ℝ × ℝ × (Fin p → ℝ) => (e.1, e.2.1)) (b, c, g) :=
    differentiableAt_fst.prodMk (differentiableAt_snd.fst)
  have h2 : DifferentiableAt ℝ (fun e : ℝ × ℝ × (Fin p → ℝ) => A (e.1, e.2.1)) (b, c, g) :=
    DifferentiableAt.comp (b, c, g) (hA.smooth (b, c) hb) h1
  exact h2.prodMk (differentiableAt_fst.prodMk differentiableAt_snd.snd)

omit hc in
lemma chart_strictly_best {alpha beta : ℝ} {gamma : Fin p → ℝ} (ha : 0 < alpha) (hb : 0 < beta)
    (hm : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 → e ≠ (beta, C alpha beta, gamma) →
      phLogLik rows (A (e.1, e.2.1)) e.1 e.2.2 < phLogLik rows alpha beta gamma) :
    IsPHStrictlyBest rows alpha beta gamma := by
  intro a b g ha' hb' hne
  have k := hm (b, C a b, g) hb' (by
    intro h
    have e1 : b = beta := congrArg Prod.fst h
    have e2 : C a b = C alpha beta := congrArg (fun e => e.2.1) h
    have e3 : g = gamma := congrArg (fun e => e.2.2) h
    apply hne
    have : a = alpha := by rw [← hA.undo a b ha' hb', e2, e1, hA.undo alpha beta ha hb]
    rw [this, e1, e3])
  simpa only [hA.undo a b ha' hb'] using k

lemma chart_top {alpha beta : ℝ} {gamma : Fin p → ℝ} (ht : IsPHTop rows alpha beta gamma) :
    IsPHStrictlyBest rows alpha beta gamma := by
  obtain ⟨ha, hb, ht⟩ := ht
  set f := fun e : ℝ × ℝ × (Fin p → ℝ) => phLogLik rows (A (e.1, e.2.1)) e.1 e.2.2 with hf
  have hv : f (beta, C alpha beta, gamma) = phLogLik rows alpha beta gamma := by
    simp only [hf, hA.undo alpha beta ha hb]
  have hloc : IsLocalMaxOn f {e | 0 < e.1} (beta, C alpha beta, gamma) := by
    have hcont := (chart_smooth hA (c := C alpha beta) gamma hb).continuousAt
    have e0 : (fun e : ℝ × ℝ × (Fin p → ℝ) => (A (e.1, e.2.1), e.1, e.2.2))
        (beta, C alpha beta, gamma) = (alpha, beta, gamma) := by
      simp only [hA.undo alpha beta ha hb]
    have := hcont.eventually (by rw [e0]; exact ht)
    refine Filter.Eventually.filter_mono nhdsWithin_le_nhds ?_
    filter_upwards [this] with e he
    rw [hv]; exact he
  have hmax : IsMaxOn f {e | 0 < e.1} (beta, C alpha beta, gamma) :=
    IsMaxOn.of_isLocalMaxOn_of_concaveOn hb hloc hc.concaveOn
  refine chart_strictly_best hA ha hb fun e he hne => ?_
  have hle : f e ≤ f (beta, C alpha beta, gamma) := hmax he
  rw [← hv]
  refine lt_of_le_of_ne hle fun heq => hne ?_
  have hmax' : IsMaxOn f {e | 0 < e.1} e := by
    intro q hq
    exact (show f q ≤ f (beta, C alpha beta, gamma) from hmax hq).trans heq.ge
  exact hc.eq_of_isMaxOn hmax' hmax he (show (0:ℝ) < beta from hb)

lemma chart_flat {alpha beta : ℝ} {gamma : Fin p → ℝ} (ht : IsPHFlat rows alpha beta gamma) :
    IsPHStrictlyBest rows alpha beta gamma := by
  obtain ⟨ha, hb, ht⟩ := ht
  refine chart_strictly_best hA ha hb fun e he hne => ?_
  have hs := (chart_smooth hA (c := C alpha beta) gamma hb).hasFDerivAt
  have e0 : (fun e : ℝ × ℝ × (Fin p → ℝ) => (A (e.1, e.2.1), e.1, e.2.2))
      (beta, C alpha beta, gamma) = (alpha, beta, gamma) := by
    simp only [hA.undo alpha beta ha hb]
  rw [← e0] at ht
  have hd := ht.comp (beta, C alpha beta, gamma) hs
  rw [ContinuousLinearMap.zero_comp] at hd
  have k := flat_highest hc (show (0:ℝ) < beta from hb) he hd hne
  simpa only [hA.undo alpha beta ha hb] using k

end chart

lemma strictly_best_unique {rows : List (PHRow p)} {a b a' b' : ℝ} {g g' : Fin p → ℝ}
    (ha : 0 < a) (hb : 0 < b) (ha' : 0 < a') (hb' : 0 < b') (h : IsPHStrictlyBest rows a b g)
    (h' : IsPHStrictlyBest rows a' b' g') : (a, b, g) = (a', b', g') := by
  by_contra hne
  exact lt_asymm (h' a b g ha hb hne) (h a' b' g' ha' hb' (Ne.symm hne))

lemma half_convex : Convex ℝ {e : ℝ × ℝ × (Fin p → ℝ) | 0 < e.1} :=
  (convex_Ioi (0:ℝ)).is_linear_preimage (IsLinearMap.mk (fun _ _ => rfl) fun _ _ => rfl)

/-- the parts of a mix of two points -/
lemma mix (x y : ℝ × ℝ × (Fin p → ℝ)) (a b : ℝ) (z : Fin p → ℝ) :
    (a • x + b • y).1 = a * x.1 + b * y.1 ∧
    (a • x + b • y).2.1 + (a • x + b • y).2.2 ⬝ᵥ z =
      a * (x.2.1 + x.2.2 ⬝ᵥ z) + b * (y.2.1 + y.2.2 ⬝ᵥ z) := by
  refine ⟨rfl, ?_⟩
  show a * x.2.1 + b * y.2.1 + (a • x.2.2 + b • y.2.2) ⬝ᵥ z = _
  rw [add_dotProduct, smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul]; ring

/-- Two points with the same shape differ in the rate of some row. -/
lemma differ {rows : List (PHRow p)} (hr : FullRank rows) {x y : ℝ × ℝ × (Fin p → ℝ)} (hne : x ≠ y)
    (hb : x.1 = y.1) :
    ∃ r ∈ rows, r.row.Says ∧ x.2.1 + x.2.2 ⬝ᵥ r.z ≠ y.2.1 + y.2.2 ⬝ᵥ r.z := by
  by_contra hc
  push Not at hc
  have k := hr (x.2.1 - y.2.1) (x.2.2 - y.2.2) fun r hr hs => by
    rw [sub_dotProduct]; linarith [hc r hr hs]
  exact hne (Prod.ext hb (Prod.ext (sub_eq_zero.mp k.1) (sub_eq_zero.mp k.2)))

/-- Of rows of full rank one says something. -/
lemma rank_says {rows : List (PHRow p)} (hr : FullRank rows) : ∃ r ∈ rows, r.row.Says := by
  by_contra hc
  push Not at hc
  exact one_ne_zero (hr 1 0 fun r hr hs => absurd hs (hc r hr)).1

/-! ## Failures and running units with late entry -/

/-- the chart: `c` is the log of `beta * alpha ^ (-beta)` -/
lemma chart_followed : Chart scaleOf (fun a b => log (b * a ^ (-b))) where
  pos _ hq := scaleOf_pos hq
  smooth q hq := by
    unfold scaleOf scaleAt
    have h1 : DifferentiableAt ℝ (fun q : ℝ × ℝ => (q.1)⁻¹) q := differentiableAt_fst.fun_inv hq.ne'
    have h2 : DifferentiableAt ℝ (fun q : ℝ × ℝ => exp q.2 / q.1) q := by
      simpa only [div_eq_mul_inv] using differentiableAt_snd.exp.fun_mul h1
    have h3 : DifferentiableAt ℝ (fun q : ℝ × ℝ => -1 / q.1) q := by
      simpa only [div_eq_mul_inv] using (differentiableAt_const (-1:ℝ)).fun_mul h1
    exact h2.rpow h3 (div_pos (exp_pos _) hq).ne'
  undo := scaleOf_chart

/-- In the chart a covariate adds `gamma ⬝ᵥ z` to the second number. -/
lemma phScale_followed {b : ℝ} (hb : 0 < b) (c : ℝ) (g z : Fin p → ℝ) :
    phScale (scaleOf (b, c)) b g z = scaleOf (b, c + g ⬝ᵥ z) := by
  simp only [phScale, scaleOf, scaleAt]
  rw [exp_add, mul_div_right_comm, mul_rpow (by positivity) (exp_pos _).le, ← exp_mul]
  congr 2; ring

/-- what a row adds, in the chart -/
noncomputable def inFollowed (r : PHRow p) (e : ℝ × ℝ × (Fin p → ℝ)) : ℝ :=
  r.row.logLik (scaleOf (e.1, e.2.1 + e.2.2 ⬝ᵥ r.z)) e.1

theorem ph_strict_followed {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : ∀ r ∈ rows, r.row.Followed) (hr : FullRank rows) :
    StrictConcaveOn ℝ {e : ℝ × ℝ × (Fin p → ℝ) | 0 < e.1}
      (fun e => phLogLik rows (scaleOf (e.1, e.2.1)) e.1 e.2.2) := by
  have k := strict_of_rows (rows := rows) half_convex (F := inFollowed) ?_ ?_
  · have same : ∀ e ∈ {e : ℝ × ℝ × (Fin p → ℝ) | 0 < e.1}, (rows.map fun r => inFollowed r e).sum =
        phLogLik rows (scaleOf (e.1, e.2.1)) e.1 e.2.2 := by
      intro e he
      unfold phLogLik
      exact congrArg List.sum (List.map_congr_left fun r _ => by
        rw [inFollowed, phScale_followed he])
    exact k.congr same
  · intro r hrow x hx y hy a b ha hb hab
    unfold inFollowed
    rw [(mix x y a b r.z).2, (mix x y a b r.z).1]
    by_cases hne : (x.1, x.2.1 + x.2.2 ⬝ᵥ r.z) = (y.1, y.2.1 + y.2.2 ⬝ᵥ r.z)
    · have e1 := congrArg Prod.fst hne
      have e2 := congrArg Prod.snd hne
      simp only at e1 e2
      rw [e1, e2, ← add_mul, ← add_mul, ← add_mul, hab, one_mul, one_mul, one_mul]
    · exact (row_followed_mean (h r hrow) (hf r hrow) hx hy hne ha hb hab).1
  · intro x hx y hy hne
    obtain ⟨r, hrow, hs, hd⟩ : ∃ r ∈ rows, r.row.Says ∧
        (x.1, x.2.1 + x.2.2 ⬝ᵥ r.z) ≠ (y.1, y.2.1 + y.2.2 ⬝ᵥ r.z) := by
      by_cases hb : x.1 = y.1
      · obtain ⟨r, h1, h2, h3⟩ := differ hr hne hb
        exact ⟨r, h1, h2, fun h' => h3 (Prod.mk.inj h').2⟩
      · obtain ⟨r, h1, h2⟩ := rank_says hr
        exact ⟨r, h1, h2, fun h' => hb (Prod.mk.inj h').1⟩
    refine ⟨r, hrow, fun a b ha hb hab => ?_⟩
    unfold inFollowed
    rw [(mix x y a b r.z).2, (mix x y a b r.z).1]
    exact (row_followed_mean (h r hrow) (hf r hrow) hx hy hd ha hb hab).2 hs

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hf : ∀ r ∈ rows, r.row.Followed)
  (hr : FullRank rows)
include h hf hr

/-- **A top is strictly the best.** Failures at known ages and units still running, late entry, any covariates of full
rank. -/
theorem ph_top_is_best_followed {alpha beta : ℝ} {gamma : Fin p → ℝ}
    (ht : IsPHTop rows alpha beta gamma) : IsPHStrictlyBest rows alpha beta gamma :=
  chart_top chart_followed (ph_strict_followed h hf hr) ht

/-- **A point where all slopes are 0 is strictly the best.** -/
theorem ph_flat_is_best_followed {alpha beta : ℝ} {gamma : Fin p → ℝ}
    (ht : IsPHFlat rows alpha beta gamma) : IsPHStrictlyBest rows alpha beta gamma :=
  chart_flat chart_followed (ph_strict_followed h hf hr) ht

/-- **One peak at most.** Two tops are the same point. -/
theorem ph_one_top_followed {a b a' b' : ℝ} {g g' : Fin p → ℝ} (ht : IsPHTop rows a b g)
    (ht' : IsPHTop rows a' b' g') : (a, b, g) = (a', b', g') :=
  strictly_best_unique ht.1 ht.2.1 ht'.1 ht'.2.1 (ph_top_is_best_followed h hf hr ht)
    (ph_top_is_best_followed h hf hr ht')

end

/-! ## No windows, rows of any kind -/

/-- the chart: `c` is `-beta * log alpha` -/
lemma chart_no_windows : Chart (fun q => exp (-q.2 / q.1)) (fun a b => -(b * log a)) where
  pos _ _ := exp_pos _
  smooth q hq := by
    have h1 : DifferentiableAt ℝ (fun q : ℝ × ℝ => (q.1)⁻¹) q := differentiableAt_fst.fun_inv hq.ne'
    have h2 : DifferentiableAt ℝ (fun q : ℝ × ℝ => -q.2 / q.1) q := by
      simpa only [div_eq_mul_inv] using differentiableAt_snd.fun_neg.fun_mul h1
    exact h2.exp
  undo _ _ ha hb := line_of_scale ha hb

lemma phScale_no_windows {b : ℝ} (c : ℝ) (g z : Fin p → ℝ) :
    phScale (exp (-c / b)) b g z = exp (-(c + g ⬝ᵥ z) / b) := by
  rw [phScale, ← exp_add]; congr 1; ring

lemma says_end {row : Row} (h : row.Legal) (hw : row.NoWindow) (hs : row.Says) :
    ∃ e, row.HasEnd e := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  obtain ⟨-, -, h⟩ := h
  cases seen with
  | failedAt x => exact ⟨x, h.1, rfl⟩
  | running x => exact ⟨x, hs, rfl⟩
  | failedBy x => exact ⟨x, h.1, rfl⟩
  | failedBetween a b => exact ⟨b, lt_of_le_of_lt h.1 h.2.1, Or.inr rfl⟩

/-- what a row adds, in the chart -/
noncomputable def inLine (r : PHRow p) (e : ℝ × ℝ × (Fin p → ℝ)) : ℝ :=
  lineRow r.row (e.1, e.2.1 + e.2.2 ⬝ᵥ r.z)

theorem ph_strict_no_windows {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hw : ∀ r ∈ rows, r.row.NoWindow)
    (hr : ((∃ r ∈ rows, ∃ x, r.row.seen = .failedAt x) ∧ FullRank rows) ∨ RankOfEnds rows) :
    StrictConcaveOn ℝ {e : ℝ × ℝ × (Fin p → ℝ) | 0 < e.1}
      (fun e => phLogLik rows (exp (-e.2.1 / e.1)) e.1 e.2.2) := by
  have k := strict_of_rows (rows := rows) half_convex (F := inLine) ?_ ?_
  · have same : ∀ e ∈ {e : ℝ × ℝ × (Fin p → ℝ) | 0 < e.1}, (rows.map fun r => inLine r e).sum =
        phLogLik rows (exp (-e.2.1 / e.1)) e.1 e.2.2 := by
      intro e _
      unfold phLogLik
      exact congrArg List.sum (List.map_congr_left fun r _ => by
        rw [inLine, lineRow, phScale_no_windows])
    exact k.congr same
  · intro r hrow x hx y hy a b ha hb hab
    unfold inLine
    rw [(mix x y a b r.z).2, (mix x y a b r.z).1]
    exact (row_mean (h r hrow) (hw r hrow) hx hy ha hb hab).1
  · intro x hx y hy hne
    have use : ∀ r ∈ rows, (((∃ v, r.row.seen = .failedAt v) ∧
        (x.1 ≠ y.1 ∨ x.2.1 + x.2.2 ⬝ᵥ r.z ≠ y.2.1 + y.2.2 ⬝ᵥ r.z)) ∨ ∃ e, r.row.HasEnd e ∧
          x.1 * log e + (x.2.1 + x.2.2 ⬝ᵥ r.z) ≠ y.1 * log e + (y.2.1 + y.2.2 ⬝ᵥ r.z)) →
        ∃ r ∈ rows, ∀ a b : ℝ, 0 < a → 0 < b → a + b = 1 →
          a * inLine r x + b * inLine r y < inLine r (a • x + b • y) := by
      intro r hrow hd
      refine ⟨r, hrow, fun a b ha hb hab => ?_⟩
      unfold inLine
      rw [(mix x y a b r.z).2, (mix x y a b r.z).1]
      exact (row_mean (h r hrow) (hw r hrow) hx hy ha hb hab).2 hd
    rcases hr with ⟨⟨r, hrow, v, hv⟩, hr⟩ | hr
    · by_cases hb : x.1 = y.1
      · obtain ⟨r, h1, h2, h3⟩ := differ hr hne hb
        obtain ⟨e, he⟩ := says_end (h r h1) (hw r h1) h2
        exact use r h1 (Or.inr ⟨e, he, by rw [hb]; exact fun h' => h3 (add_left_cancel h')⟩)
      · exact use r hrow (Or.inl ⟨⟨v, hv⟩, Or.inl hb⟩)
    · have : ∃ r ∈ rows, ∃ e, r.row.HasEnd e ∧
          x.1 * log e + (x.2.1 + x.2.2 ⬝ᵥ r.z) ≠ y.1 * log e + (y.2.1 + y.2.2 ⬝ᵥ r.z) := by
        by_contra hc
        push Not at hc
        have k := hr (x.2.1 - y.2.1) (x.2.2 - y.2.2) (x.1 - y.1) fun r hrow e he => by
          rw [sub_dotProduct]; linarith [hc r hrow e he]
        exact hne (Prod.ext (sub_eq_zero.mp k.2.2)
          (Prod.ext (sub_eq_zero.mp k.1) (sub_eq_zero.mp k.2.1)))
      obtain ⟨r, hrow, e, he, hd⟩ := this
      exact use r hrow (Or.inr ⟨e, he, hd⟩)

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow)
  (hr : ((∃ r ∈ rows, ∃ x, r.row.seen = .failedAt x) ∧ FullRank rows) ∨ RankOfEnds rows)
include h hw hr

/-- **A top is strictly the best.** No windows, rows of any kind. -/
theorem ph_top_is_best_no_windows {alpha beta : ℝ} {gamma : Fin p → ℝ}
    (ht : IsPHTop rows alpha beta gamma) : IsPHStrictlyBest rows alpha beta gamma :=
  chart_top chart_no_windows (ph_strict_no_windows h hw hr) ht

/-- **A point where all slopes are 0 is strictly the best.** -/
theorem ph_flat_is_best_no_windows {alpha beta : ℝ} {gamma : Fin p → ℝ}
    (ht : IsPHFlat rows alpha beta gamma) : IsPHStrictlyBest rows alpha beta gamma :=
  chart_flat chart_no_windows (ph_strict_no_windows h hw hr) ht

/-- **One peak at most.** Two tops are the same point. -/
theorem ph_one_top_no_windows {a b a' b' : ℝ} {g g' : Fin p → ℝ} (ht : IsPHTop rows a b g)
    (ht' : IsPHTop rows a' b' g') : (a, b, g) = (a', b', g') :=
  strictly_best_unique ht.1 ht.2.1 ht'.1 ht'.2.1 (ph_top_is_best_no_windows h hw hr ht)
    (ph_top_is_best_no_windows h hw hr ht')

end

/-! ## One sample: a regression without covariates -/

/-- A *flat point* of a sample's log-likelihood: both slopes are 0 there. -/
def IsFlat (rows : List Row) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ HasFDerivAt (fun q : ℝ × ℝ => logLik rows q.1 q.2)
    (0 : ℝ × ℝ →L[ℝ] ℝ) (alpha, beta)

/-- the sample as a regression without covariates -/
def plain (rows : List Row) : List (PHRow 0) := rows.map fun row => ⟨row, 0⟩

lemma phLogLik_plain (rows : List Row) (a b : ℝ) (g : Fin 0 → ℝ) :
    phLogLik (plain rows) a b g = logLik rows a b := by
  have e : ∀ row : Row, row.logLik (phScale a b g (0 : Fin 0 → ℝ)) b = row.logLik a b := fun row => by
    rw [phScale, dotProduct_zero, neg_zero, zero_div, exp_zero, mul_one]
  unfold phLogLik plain logLik
  rw [List.map_map]
  exact congrArg List.sum (List.map_congr_left fun row _ => e row)

lemma flat_plain {rows : List Row} {alpha beta : ℝ} (h : IsFlat rows alpha beta) :
    IsPHFlat (plain rows) alpha beta 0 := by
  refine ⟨h.1, h.2.1, ?_⟩
  have e : (fun q : ℝ × ℝ × (Fin 0 → ℝ) => phLogLik (plain rows) q.1 q.2.1 q.2.2) =
      (fun q : ℝ × ℝ => logLik rows q.1 q.2) ∘ fun q : ℝ × ℝ × (Fin 0 → ℝ) => (q.1, q.2.1) :=
    funext fun q => phLogLik_plain rows q.1 q.2.1 q.2.2
  rw [e]
  have h1 : DifferentiableAt ℝ (fun q : ℝ × ℝ × (Fin 0 → ℝ) => (q.1, q.2.1)) (alpha, beta, 0) :=
    differentiableAt_fst.prodMk differentiableAt_snd.fst
  have h2 : HasFDerivAt (fun q : ℝ × ℝ => logLik rows q.1 q.2) (0 : ℝ × ℝ →L[ℝ] ℝ)
      ((fun q : ℝ × ℝ × (Fin 0 → ℝ) => (q.1, q.2.1)) (alpha, beta, 0)) := h.2.2
  have k := h2.comp (alpha, beta, (0 : Fin 0 → ℝ)) h1.hasFDerivAt
  rwa [ContinuousLinearMap.zero_comp] at k

lemma best_plain {rows : List Row} {alpha beta : ℝ}
    (h : IsPHStrictlyBest (plain rows) alpha beta 0) (a b : ℝ) (ha : 0 < a) (hb : 0 < b)
    (hne : (a, b) ≠ (alpha, beta)) : logLik rows a b < logLik rows alpha beta := by
  have k := h a b 0 ha hb fun e => hne (by
    have e1 := (Prod.mk.inj e).1
    have e2 := (Prod.mk.inj (Prod.mk.inj e).2).1
    rw [e1, e2])
  rwa [phLogLik_plain, phLogLik_plain] at k

lemma mem_plain {rows : List Row} {P : Row → Prop} (h : ∀ row ∈ rows, P row) :
    ∀ r ∈ plain rows, P r.row := by
  intro r hr
  obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
  exact h row hrow

/-- **Failures and running units with late entry:** a point where both slopes are 0 is strictly the best, so
there is one at most. -/
theorem flat_is_best_followed {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
    {alpha beta : ℝ} (ht : IsFlat rows alpha beta) :
    ∀ a b : ℝ, 0 < a → 0 < b → (a, b) ≠ (alpha, beta) → logLik rows a b < logLik rows alpha beta := by
  obtain ⟨row, hrow, -, hs⟩ := one_says h hf hd
  refine best_plain (ph_flat_is_best_followed (mem_plain h) (mem_plain hf) ?_ (flat_plain ht))
  intro c kappa hk
  have := hk ⟨row, 0⟩ (List.mem_map_of_mem hrow) hs
  rw [dotProduct_zero, add_zero] at this
  exact ⟨this, Subsingleton.elim _ _⟩

/-- **No windows:** the same. -/
theorem flat_is_best_no_windows {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) (h2 : TwoAges rows) {alpha beta : ℝ}
    (ht : IsFlat rows alpha beta) :
    ∀ a b : ℝ, 0 < a → 0 < b → (a, b) ≠ (alpha, beta) → logLik rows a b < logLik rows alpha beta := by
  refine best_plain (ph_flat_is_best_no_windows (mem_plain h) (mem_plain hw) ?_ (flat_plain ht))
  rcases h2 with ⟨row, hrow, x, hx⟩ | ⟨e, e', hee, ⟨row, hrow, he⟩, row', hrow', he'⟩
  · refine Or.inl ⟨⟨_, List.mem_map_of_mem hrow, x, hx⟩, fun c kappa hk => ?_⟩
    have := hk ⟨row, 0⟩ (List.mem_map_of_mem hrow) (by simp [Row.Says, hx])
    rw [dotProduct_zero, add_zero] at this
    exact ⟨this, Subsingleton.elim _ _⟩
  · refine Or.inr fun c kappa d hk => ?_
    have k1 := hk ⟨row, 0⟩ (List.mem_map_of_mem hrow) e he
    have k2 := hk ⟨row', 0⟩ (List.mem_map_of_mem hrow') e' he'
    rw [dotProduct_zero, add_zero] at k1 k2
    have hl : log e - log e' ≠ 0 := sub_ne_zero.mpr fun hl => hee (log_injOn_pos he.1 he'.1 hl)
    have hd : d = 0 := by
      have : d * (log e - log e') = 0 := by linarith
      exact (mul_eq_zero.mp this).resolve_right hl
    rw [hd, zero_mul, add_zero] at k1
    exact ⟨k1, Subsingleton.elim _ _, hd⟩

end Surpyval

#print axioms Surpyval.ph_top_is_best_followed
#print axioms Surpyval.ph_flat_is_best_followed
#print axioms Surpyval.ph_one_top_followed
#print axioms Surpyval.ph_top_is_best_no_windows
#print axioms Surpyval.ph_flat_is_best_no_windows
#print axioms Surpyval.ph_one_top_no_windows
#print axioms Surpyval.flat_is_best_followed
#print axioms Surpyval.flat_is_best_no_windows
