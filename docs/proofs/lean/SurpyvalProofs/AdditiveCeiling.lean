import SurpyvalProofs.AdditiveCompact

/-!
# Additive hazards: ceilings for the log-likelihood over all coefficients

Theorems A6, A7 and A8 of `docs/proofs/additive_distributional.rst`: a ceiling at a baseline (`additive_ceiling`, for any baseline), over a box of places and spreads
(`additive_ceiling_box`), and far off (`additive_ceiling_left`, `additive_ceiling_right_exp`, `additive_ceiling_right`). A baseline is given here by `a` and `s`: its
cumulative hazard is `G (a + s y)`, so `a = -s m` (`lineBase_eq`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveCeiling

open Surpyval.AdditiveDefinitions

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- The baseline of a law with `z = a + s y`. -/
noncomputable def lineBase (L : Law) (a s : ℝ) : Base where
  haz x := s * L.g (a + s * L.y x) * L.J x
  cum x := L.G (a + s * L.y x)

/-- It is the one with the place `m` where `a = -s m`. -/
lemma lineBase_eq (L : Law) (m s : ℝ) : L.base m s = lineBase L (-(s * m)) s := by
  simp only [Law.base, lineBase]
  congr 1 <;> funext x <;> rw [show s * (L.y x - m) = -(s * m) + s * L.y x by ring]

/-- The numbers `μ` balance: they are above 0 at the failures, and `sum μ n z` over the failures is `sum n x z` over all units. -/
def Balanced (D : AddData ι p) (μ : ι → ℝ) : Prop := (∀ i ∈ D.failed, 0 < μ i) ∧ ∑ i ∈ D.failed, (D.n i * μ i) • D.z i = ∑ i, (D.n i * D.x i) • D.z i

/-- The ceiling `C` of the page at a baseline. -/
noncomputable def ceil (D : AddData ι p) (μ : ι → ℝ) (B : Base) : ℝ :=
  ∑ i ∈ D.failed, D.n i * (μ i * B.haz (D.x i) - 1 - log (μ i)) - ∑ i, D.n i * B.cum (D.x i)

/-- **Theorem A6** of additive_distributional.rst. If numbers `μ` balance, the log-likelihood is at most `C`, whatever the coefficients are: at every place and spread,
and for any other baseline. -/
theorem additive_ceiling {D : AddData ι p} (hD : D.Legal) {μ : ι → ℝ} (hμ : Balanced D μ) (B : Base) {β : Fin p → ℝ} (hf : D.Finite B β) :
    D.logLik B β ≤ ceil D μ B := by
  have h1 : ∀ i ∈ D.failed, D.n i * log (D.haz B β i) ≤ D.n i * (μ i * D.haz B β i - 1 - log (μ i)) := fun i hi => by
    refine mul_le_mul_of_nonneg_left ?_ (hD.n_pos i).le
    have h2 := log_le_sub_one_of_pos (mul_pos (hμ.1 i hi) (hf.2 i hi))
    rw [log_mul (hμ.1 i hi).ne' (hf.2 i hi).ne'] at h2
    linarith
  have h2 : ∑ i ∈ D.failed, D.n i * μ i * (β ⬝ᵥ D.z i) = ∑ i, D.n i * D.x i * (β ⬝ᵥ D.z i) := by
    have := congrArg (fun q => β ⬝ᵥ q) hμ.2
    simpa only [dotProduct_sum, dotProduct_smul, smul_eq_mul] using this
  have h3 := Finset.sum_le_sum h1
  have e1 : ∑ i ∈ D.failed, D.n i * (μ i * D.haz B β i - 1 - log (μ i)) =
      ∑ i ∈ D.failed, D.n i * (μ i * B.haz (D.x i) - 1 - log (μ i)) + ∑ i ∈ D.failed, D.n i * μ i * (β ⬝ᵥ D.z i) := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by unfold AddData.haz; ring
  have e2 : ∑ i, D.n i * D.cum B β i = ∑ i, D.n i * B.cum (D.x i) + ∑ i, D.n i * D.x i * (β ⬝ᵥ D.z i) := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by unfold AddData.cum; ring
  unfold AddData.logLik ceil
  linarith

/-- What the page adds: at a baseline the ceiling touches. If the slope of the log-likelihood in the coefficients is 0 at `β`, the `μ = 1 / h` balance and the two sides are
equal. -/
lemma ceiling_touches {D : AddData ι p} {B : Base} {β : Fin p → ℝ} (hf : D.Finite B β)
    (h0 : ∑ i ∈ D.failed, (D.n i / D.haz B β i) • D.z i = ∑ i, (D.n i * D.x i) • D.z i) :
    Balanced D (fun i => 1 / D.haz B β i) ∧ D.logLik B β = ceil D (fun i => 1 / D.haz B β i) B := by
  have hb : Balanced D (fun i => 1 / D.haz B β i) := ⟨fun i hi => one_div_pos.2 (hf.2 i hi), by simpa only [mul_one_div] using h0⟩
  refine ⟨hb, ?_⟩
  have h2 : ∑ i ∈ D.failed, D.n i * (1 / D.haz B β i) * (β ⬝ᵥ D.z i) = ∑ i, D.n i * D.x i * (β ⬝ᵥ D.z i) := by
    have := congrArg (fun q => β ⬝ᵥ q) hb.2
    simpa only [dotProduct_sum, dotProduct_smul, smul_eq_mul] using this
  have e1 : ∑ i ∈ D.failed, D.n i * log (D.haz B β i) =
      ∑ i ∈ D.failed, D.n i * (1 / D.haz B β i * B.haz (D.x i) - 1 - log (1 / D.haz B β i)) + ∑ i ∈ D.failed, D.n i * (1 / D.haz B β i) * (β ⬝ᵥ D.z i) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i hi => ?_
    have h3 := (hf.2 i hi).ne'
    have h4 : 1 / D.haz B β i * B.haz (D.x i) + 1 / D.haz B β i * (β ⬝ᵥ D.z i) = 1 := by
      rw [← mul_add]; exact one_div_mul_cancel h3
    rw [one_div, log_inv, ← one_div]; linear_combination -(D.n i) * h4
  have e2 : ∑ i, D.n i * D.cum B β i = ∑ i, D.n i * B.cum (D.x i) + ∑ i, D.n i * D.x i * (β ⬝ᵥ D.z i) := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by unfold AddData.cum; ring
  unfold AddData.logLik ceil
  linarith

/-! ## Over a box -/

/-- The slope of `log g`. -/
noncomputable def q : Law → ℝ → ℝ
  | .weibull, _ | .gumbel, _ => 1
  | .logLogistic, z | .logistic, z => 1 / (1 + exp z)
  | .logNormal, z | .normal, z => bell z / tailN z - z

lemma hasDeriv_logis (z : ℝ) : HasDerivAt (fun z => log (exp z / (1 + exp z))) (1 / (1 + exp z)) z := by
  have h : ∀ z : ℝ, log (exp z / (1 + exp z)) = z - log (1 + exp z) := fun z => by
    have : 0 < 1 + exp z := by positivity
    rw [log_div (exp_ne_zero z) this.ne', log_exp]
  have hp : 0 < 1 + exp z := by positivity
  simp only [h]
  refine ((hasDerivAt_id z).sub (((hasDerivAt_exp z).const_add 1).log hp.ne')).congr_deriv ?_
  field_simp; ring

/-- `q` is the slope of `log g`, as the page has it. -/
lemma q_slope (L : Law) (z : ℝ) : HasDerivAt (fun z => log (L.g z)) (q L z) z := by
  have he : HasDerivAt (fun z => log (exp z)) 1 z := by simp only [log_exp]; exact hasDerivAt_id' z
  have hn : HasDerivAt (fun z => log (hazN z)) (hazN z - z) z :=
    ((hasDeriv_hazN z).log (hazN_pos z).ne').congr_deriv (by field_simp [(hazN_pos z).ne'])
  cases L
  exacts [he, he, hasDeriv_logis z, hasDeriv_logis z, hn, hn]

/-- A function whose slope falls is at most its tangent. -/
lemma tangent_above {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (ha : Antitone f') (x x0 : ℝ) : f x ≤ f x0 + f' x0 * (x - x0) := by
  rcases lt_trichotomy x x0 with h | h | h
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope f f' h (fun y _ => (hf y).continuousAt.continuousWithinAt) fun y _ => hf y
    rw [eq_div_iff (by linarith)] at e
    nlinarith [ha hc.2.le]
  · subst h; simp
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope f f' h (fun y _ => (hf y).continuousAt.continuousWithinAt) fun y _ => hf y
    rw [eq_div_iff (by linarith)] at e
    nlinarith [ha hc.1.le]

/-- `log g` is concave for each of the three laws. -/
lemma log_g_tangent (L : Law) (z z0 : ℝ) : log (L.g z) ≤ log (L.g z0) + q L z0 * (z - z0) := by
  have he : log (exp z) ≤ log (exp z0) + 1 * (z - z0) := by rw [log_exp, log_exp]; linarith
  have hl := tangent_above hasDeriv_logis (fun a b hab => one_div_le_one_div_of_le (by positivity) (by linarith [exp_le_exp.2 hab])) z z0
  have hn := log_hazN_tangent z z0
  cases L
  exacts [he, he, hl, hl, hn, hn]

/-- `G` is convex. -/
lemma G_tangent (L : Law) (z z0 : ℝ) : L.G z0 + L.g z0 * (z - z0) ≤ L.G z := by
  have := tangent_above (f := fun z => -L.G z) (f' := fun z => -L.g z) (fun z => (L.hasDeriv_G z).neg) (fun a b hab => neg_le_neg (L.g_mono.monotone hab)) z z0
  linarith

/-- A convex function over a box is highest at a corner. -/
lemma convex_corners {f : ℝ × ℝ → ℝ} (hf : ConvexOn ℝ univ f) {α τ M : ℝ} (h : ∀ da ∈ ({-α, α} : Set ℝ), ∀ ds ∈ ({-τ, τ} : Set ℝ), f (da, ds) ≤ M) {da ds : ℝ}
    (ha : |da| ≤ α) (hs : |ds| ≤ τ) : f (da, ds) ≤ M := by
  have hc := hf.convex_le M
  have h1 : ({-α, α} : Set ℝ) ×ˢ ({-τ, τ} : Set ℝ) ⊆ {x | x ∈ univ ∧ f x ≤ M} := fun x hx => ⟨mem_univ _, h x.1 hx.1 x.2 hx.2⟩
  have h2 := convexHull_min h1 hc
  rw [convexHull_prod, convexHull_pair, convexHull_pair, segment_eq_Icc (by linarith [abs_nonneg da]), segment_eq_Icc (by linarith [abs_nonneg ds])] at h2
  exact (h2 (show (da, ds) ∈ _ from ⟨abs_le.1 ha, abs_le.1 hs⟩)).2

/-- What Theorem A7 works out at a corner `(da, ds)` of the box around `(a0, s0)`. -/
noncomputable def cornerValue (D : AddData ι p) (L : Law) (μ : ι → ℝ) (a0 s0 da ds : ℝ) : ℝ :=
  ∑ i ∈ D.failed, D.n i * μ i * (lineBase L a0 s0).haz (D.x i) * exp (ds / s0 + q L (a0 + s0 * L.y (D.x i)) * (da + ds * L.y (D.x i))) -
    ∑ i, D.n i * (L.G (a0 + s0 * L.y (D.x i)) + L.g (a0 + s0 * L.y (D.x i)) * (da + ds * L.y (D.x i))) - ∑ i ∈ D.failed, D.n i * (1 + log (μ i))

/-- The proof of Theorem A7. It asks of the box only that its middle has `s0 > 0`, and holds at each of its points with `s ≥ 0`: a strip of the code can go down to `s = 0`. -/
lemma ceiling_box (L : Law) {D : AddData ι p} (hD : D.Legal) {μ : ι → ℝ} (hμ : ∀ i ∈ D.failed, 0 < μ i) {a0 s0 α τ M : ℝ} (hs0' : 0 < s0)
    (h : ∀ da ∈ ({-α, α} : Set ℝ), ∀ ds ∈ ({-τ, τ} : Set ℝ), cornerValue D L μ a0 s0 da ds ≤ M) {a s : ℝ} (hs' : 0 ≤ s) (ha : |a - a0| ≤ α) (hs : |s - s0| ≤ τ) :
    ceil D μ (lineBase L a s) ≤ M := by
  -- the number of the page is convex
  have hexp : ∀ (c u v w : ℝ), 0 ≤ c → ConvexOn ℝ univ fun d : ℝ × ℝ => c * exp (d.2 * u + v * (d.1 + d.2 * w)) := by
    intro c u v w hc
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have h1 := convexOn_exp.2 (mem_univ (x.2 * u + v * (x.1 + x.2 * w))) (mem_univ (y.2 * u + v * (y.1 + y.2 * w))) ha hb hab
    simp only [smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd] at h1 ⊢
    rw [show (a * x.2 + b * y.2) * u + v * (a * x.1 + b * y.1 + (a * x.2 + b * y.2) * w) =
      a * (x.2 * u + v * (x.1 + x.2 * w)) + b * (y.2 * u + v * (y.1 + y.2 * w)) by ring]
    nlinarith [mul_le_mul_of_nonneg_left h1 hc]
  have hconv : ConvexOn ℝ univ fun d : ℝ × ℝ => cornerValue D L μ a0 s0 d.1 d.2 := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    simp only [cornerValue, smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd]
    have h1 : ∀ i ∈ D.failed, D.n i * μ i * (lineBase L a0 s0).haz (D.x i) *
        exp ((a * x.2 + b * y.2) / s0 + q L (a0 + s0 * L.y (D.x i)) * (a * x.1 + b * y.1 + (a * x.2 + b * y.2) * L.y (D.x i))) ≤
        a * (D.n i * μ i * (lineBase L a0 s0).haz (D.x i) * exp (x.2 / s0 + q L (a0 + s0 * L.y (D.x i)) * (x.1 + x.2 * L.y (D.x i)))) +
        b * (D.n i * μ i * (lineBase L a0 s0).haz (D.x i) * exp (y.2 / s0 + q L (a0 + s0 * L.y (D.x i)) * (y.1 + y.2 * L.y (D.x i)))) := by
      intro i hi
      have hc : 0 ≤ D.n i * μ i * (lineBase L a0 s0).haz (D.x i) := by
        have := hD.n_pos i; have := hμ i hi; have := L.g_pos (a0 + s0 * L.y (D.x i)); have := L.J_pos (hD.x_pos i)
        simp only [lineBase]; positivity
      have := (hexp _ (1 / s0) (q L (a0 + s0 * L.y (D.x i))) (L.y (D.x i)) hc).2 (mem_univ x) (mem_univ y) ha hb hab
      simpa only [smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, mul_one_div] using this
    have h2 := Finset.sum_le_sum h1
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at h2
    have h3 : ∑ i, D.n i * (L.G (a0 + s0 * L.y (D.x i)) + L.g (a0 + s0 * L.y (D.x i)) * (a * x.1 + b * y.1 + (a * x.2 + b * y.2) * L.y (D.x i))) =
        a * ∑ i, D.n i * (L.G (a0 + s0 * L.y (D.x i)) + L.g (a0 + s0 * L.y (D.x i)) * (x.1 + x.2 * L.y (D.x i))) +
        b * ∑ i, D.n i * (L.G (a0 + s0 * L.y (D.x i)) + L.g (a0 + s0 * L.y (D.x i)) * (y.1 + y.2 * L.y (D.x i))) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      linear_combination -(D.n i * L.G (a0 + s0 * L.y (D.x i))) * hab
    rw [h3]
    have h4 : ∑ i ∈ D.failed, D.n i * (1 + log (μ i)) = a * ∑ i ∈ D.failed, D.n i * (1 + log (μ i)) + b * ∑ i ∈ D.failed, D.n i * (1 + log (μ i)) := by
      rw [← add_mul, hab, one_mul]
    linarith
  have hbox := convex_corners hconv h ha hs
  refine le_trans ?_ hbox
  -- the tangents at the middle
  have hz : ∀ i, a + s * L.y (D.x i) = a0 + s0 * L.y (D.x i) + ((a - a0) + (s - s0) * L.y (D.x i)) := fun i => by ring
  have h1 : ∀ i ∈ D.failed, D.n i * (μ i * (lineBase L a s).haz (D.x i) - 1 - log (μ i)) ≤
      D.n i * μ i * (lineBase L a0 s0).haz (D.x i) * exp ((s - s0) / s0 + q L (a0 + s0 * L.y (D.x i)) * ((a - a0) + (s - s0) * L.y (D.x i))) -
        D.n i * (1 + log (μ i)) := by
    intro i hi
    have hJ := L.J_pos (hD.x_pos i)
    have h2 := log_g_tangent L (a + s * L.y (D.x i)) (a0 + s0 * L.y (D.x i))
    rcases hs'.eq_or_lt with rfl | hs'
    · have p2 := L.g_pos (a0 + s0 * L.y (D.x i))
      have p3 := hD.n_pos i
      have p4 := hμ i hi
      have e : (lineBase L a 0).haz (D.x i) = 0 := by simp only [lineBase, zero_mul]
      have : 0 ≤ D.n i * μ i * (lineBase L a0 s0).haz (D.x i) * exp ((0 - s0) / s0 + q L (a0 + s0 * L.y (D.x i)) * ((a - a0) + (0 - s0) * L.y (D.x i))) := by
        simp only [lineBase]; positivity
      rw [e, mul_zero]; linarith
    have h3 : log s ≤ log s0 + (s - s0) / s0 := by
      have := log_le_sub_one_of_pos (div_pos hs' hs0')
      rw [log_div hs'.ne' hs0'.ne'] at this
      rw [sub_div, div_self hs0'.ne']; linarith
    have h4 : s * L.g (a + s * L.y (D.x i)) ≤ s0 * L.g (a0 + s0 * L.y (D.x i)) *
        exp ((s - s0) / s0 + q L (a0 + s0 * L.y (D.x i)) * ((a - a0) + (s - s0) * L.y (D.x i))) := by
      have p1 := L.g_pos (a + s * L.y (D.x i))
      have p2 := L.g_pos (a0 + s0 * L.y (D.x i))
      rw [← log_le_log_iff (mul_pos hs' p1) (by positivity), log_mul hs'.ne' p1.ne', log_mul (by positivity) (exp_ne_zero _), log_mul hs0'.ne' p2.ne', log_exp]
      have e : a + s * L.y (D.x i) - (a0 + s0 * L.y (D.x i)) = (a - a0) + (s - s0) * L.y (D.x i) := by ring
      rw [e] at h2; linarith
    have h5 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h4 hJ.le) (mul_nonneg (hD.n_pos i).le (hμ i hi).le)
    simp only [lineBase]; linarith
  have h2 : ∀ i, D.n i * (L.G (a0 + s0 * L.y (D.x i)) + L.g (a0 + s0 * L.y (D.x i)) * ((a - a0) + (s - s0) * L.y (D.x i))) ≤ D.n i * (lineBase L a s).cum (D.x i) :=
    fun i => by
      refine mul_le_mul_of_nonneg_left ?_ (hD.n_pos i).le
      have := G_tangent L (a + s * L.y (D.x i)) (a0 + s0 * L.y (D.x i))
      rw [show a + s * L.y (D.x i) - (a0 + s0 * L.y (D.x i)) = (a - a0) + (s - s0) * L.y (D.x i) by ring] at this
      exact this
  have h3 := Finset.sum_le_sum h1
  rw [Finset.sum_sub_distrib] at h3
  have h4 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => h2 i
  unfold ceil cornerValue
  linarith

/-- **Theorem A7** of additive_distributional.rst. Over a box of places and spreads `C` is at most the largest of four numbers, one for each corner: if none of them is above `M`,
`C` is nowhere in the box above `M`. -/
theorem additive_ceiling_box (L : Law) {D : AddData ι p} (hD : D.Legal) {μ : ι → ℝ} (hμ : ∀ i ∈ D.failed, 0 < μ i) {a0 s0 α τ M : ℝ} (hs0 : τ < s0)
    (h : ∀ da ∈ ({-α, α} : Set ℝ), ∀ ds ∈ ({-τ, τ} : Set ℝ), cornerValue D L μ a0 s0 da ds ≤ M) {a s : ℝ} (ha : |a - a0| ≤ α) (hs : |s - s0| ≤ τ) :
    ceil D μ (lineBase L a s) ≤ M :=
  ceiling_box L hD hμ (by linarith [abs_nonneg (s - s0)]) h (by linarith [(abs_le.1 hs).1]) ha hs

end Surpyval.AdditiveCeiling

#print axioms Surpyval.AdditiveCeiling.additive_ceiling
#print axioms Surpyval.AdditiveCeiling.additive_ceiling_box
