import SurpyvalProofs.LargerFamiliesHeldRow
import SurpyvalProofs.LargerFamiliesCells

/-!
**Theorem 5** of larger_families.rst: next to the Normal, a bound on every member whose shape is in a cell, from three members at the shape in the
middle and three at one more.
-/

open Real Set MeasureTheory Filter Topology
open scoped RealInnerProductSpace
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesNormalShape Surpyval.LargerFamiliesMoments Surpyval.LargerFamiliesHeld
open Surpyval.LargerFamiliesHeldRow Surpyval.LargerFamiliesTilt Surpyval.LargerFamiliesStirling Surpyval.LargerFamiliesLaws
open Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesPlace Surpyval.LargerFamiliesCeilings

namespace Surpyval.LargerFamiliesNearNormal

variable {Q q M : ℝ} {p x : ℝ × ℝ}

/-! ## One row -/

/-- The log of what a row adds for one unit, at the shape `Q` and the spread and place `p`. -/
noncomputable def term (Q : ℝ) (known : Known) (p : ℝ × ℝ) : ℝ := log (known.lik (placed (gw Q) p.1 p.2))

/-- The ends of its range on the scale of `w`. -/
def wends (p : ℝ × ℝ) : Known → ℝ × ℝ
  | .failedBetween l r => (p.1 * l - p.2, p.1 * r - p.2)
  | .failedAt y => (p.1 * y - p.2, p.1 * y - p.2)
  | .running y => (p.1 * y - p.2, p.1 * y - p.2)
  | .failedBy y => (p.1 * y - p.2, p.1 * y - p.2)

lemma chance_placed (d : ℝ → ℝ) (hp : 0 < p.1) (y z : ℝ) : ∫ t in Ici y, placed d p.1 p.2 t = ∫ w in Ici (p.1 * y - p.2), d w ∧
    ∫ t in Iic y, placed d p.1 p.2 t = ∫ w in Iic (p.1 * y - p.2), d w ∧
    ∫ t in Icc y z, placed d p.1 p.2 t = ∫ w in Icc (p.1 * y - p.2) (p.1 * z - p.2), d w := by
  have h1 : ∀ u y : ℝ, y ≤ (u + p.2) / p.1 ↔ p.1 * y - p.2 ≤ u := fun u y => by
    rw [le_div_iff₀ hp]; constructor <;> intro h <;> linarith
  have h2 : ∀ u y : ℝ, (u + p.2) / p.1 ≤ y ↔ u ≤ p.1 * y - p.2 := fun u y => by
    rw [div_le_iff₀ hp]; constructor <;> intro h <;> linarith
  refine ⟨?_, ?_, ?_⟩
  · rw [integral_placed _ hp _ measurableSet_Ici, integral_indicator (measurable_allowed measurableSet_Ici _ _)]
    congr 2; ext u; exact h1 u y
  · rw [integral_placed _ hp _ measurableSet_Iic, integral_indicator (measurable_allowed measurableSet_Iic _ _)]
    congr 2; ext u; exact h2 u y
  · rw [integral_placed _ hp _ measurableSet_Icc, integral_indicator (measurable_allowed measurableSet_Icc _ _)]
    congr 2; ext u; exact and_congr (h1 u y) (h2 u z)

/-- A failure at a known age adds `log ρ` and the log density of `w`; the others the log of a chance. -/
lemma term_eq (hp : 0 < p.1) (known : Known) : term Q known p = match known with
    | .failedAt y => log p.1 + fw (Q, p.1 * y - p.2)
    | .running y => log (chance .running Q (wends p (.running y)))
    | .failedBy y => log (chance .failedBy Q (wends p (.failedBy y)))
    | .failedBetween l r => log (chance .between Q (wends p (.failedBetween l r))) := by
  cases known with
  | failedAt y =>
    show log (p.1 * gw Q (p.1 * y - p.2)) = _
    rw [log_mul hp.ne' (gw_pos _ _).ne', gw, log_exp]
  | running y => exact congrArg log (chance_placed (gw Q) hp y y).1
  | failedBy y => exact congrArg log (chance_placed (gw Q) hp y y).2.1
  | failedBetween l r => exact congrArg log (chance_placed (gw Q) hp l r).2.2

/-- The slopes of the row's term in `(ρ, a)` at the shape `c` and the point `x`. -/
noncomputable def coef (c : ℝ) (x : ℝ × ℝ) : Known → ℝ × ℝ
  | .failedAt y => (1 / x.1 + lam c (x.1 * y - x.2) * y, -lam c (x.1 * y - x.2))
  | .running y => ((slopes .running c (wends x (.running y))).1 * y, -(slopes .running c (wends x (.running y))).1)
  | .failedBy y => ((slopes .failedBy c (wends x (.failedBy y))).2 * y, -(slopes .failedBy c (wends x (.failedBy y))).2)
  | .failedBetween l r => ((slopes .between c (wends x (.failedBetween l r))).1 * l + (slopes .between c (wends x (.failedBetween l r))).2 * r,
      -((slopes .between c (wends x (.failedBetween l r))).1 + (slopes .between c (wends x (.failedBetween l r))).2))

/-- The bound of Lemma 7 for the row, with its slopes at the shape `c` and the point `x` held, is at most `M` at every shape up to `q`. -/
def RowBelow (c : ℝ) (x : ℝ × ℝ) (q M : ℝ) : Known → Prop
  | .failedAt y => lam c (x.1 * y - x.2) * q < 1 ∧
      lam c (x.1 * y - x.2) ^ 4 * max 1 (1 / (1 - lam c (x.1 * y - x.2) * q) ^ 2) ≤ M
  | .running y => Kind.running.Below (slopes .running c (wends x (.running y))) q M
  | .failedBy y => Kind.failedBy.Below (slopes .failedBy c (wends x (.failedBy y))) q M
  | .failedBetween l r => Kind.between.Below (slopes .between c (wends x (.failedBetween l r))) q M

/-- A failure: with its slope `m` held, Lemma 6 and Lemma 5. -/
lemma failure_row {a b c θ w w' : ℝ} (hq1 : q ≤ 1 / 4) (ha : a ∈ Ioo 0 q) (hb : b ∈ Ioo 0 q) (hc : c ∈ Ioo 0 q) (hθ : 0 < θ) (hbc : b - c = θ * (c - a))
    (hm : lam c w * q < 1) (hM : lam c w ^ 4 * max 1 (1 / (1 - lam c w * q) ^ 2) ≤ M) :
    fw (b, w') ≤ fw (c, w) + lam c w * (w' - w) + θ * (fw (c, w) - fw (a, w)) + (-1 / 6 + q ^ 4 / 12 + M / 6) * ((b - c) * (b - a)) / 2 := by
  set m := lam c w with hmd
  set K := -1 / 6 + q ^ 4 / 12 + M / 6 with hK
  have hq0 : 0 < q := hc.1.trans hc.2
  have small : ∀ Q ∈ Ioo 0 q, m * Q < 1 ∧ (1 - m * q) ⊓ 1 ≤ 1 - m * Q := by
    intro Q hQ
    rcases le_total m 0 with h | h
    · have : m * Q ≤ 0 := mul_nonpos_of_nonpos_of_nonneg h hQ.1.le
      exact ⟨by linarith, (min_le_right _ _).trans (by linarith)⟩
    · have : m * Q ≤ m * q := mul_le_mul_of_nonneg_left hQ.2.le h
      exact ⟨by linarith, (min_le_left _ _).trans (by linarith)⟩
  -- the highest value over `w` with the slope held
  let F : ℝ → ℝ := fun Q => cw Q + m ^ 2 * gee (m * Q)
  have up : ∀ Q ∈ Ioo 0 q, ∀ z, fw (Q, z) - m * z ≤ F Q := fun Q hQ z => by
    rw [fw_eq (ne_of_gt hQ.1)]; exact (ggamma_tilted_highest (ne_of_gt hQ.1) (small Q hQ).1).1 z
  have at_c : fw (c, w) - m * w = F c := by
    have h := (ggamma_tilted_highest (ne_of_gt hc.1) (small c hc).1).2
    have e : log (1 - m * c) / c = w := by
      rw [hmd, one_sub_lam (ne_of_gt hc.1), log_exp, mul_div_cancel_left₀ _ (ne_of_gt hc.1)]
    rw [e, ← fw_eq (ne_of_gt hc.1)] at h
    exact h
  have conc : ConcaveOn ℝ (Ioo 0 q) fun Q => F Q - K * Q ^ 2 / 2 := by
    have d1 : ∀ Q ∈ Ioo 0 q, HasDerivAt (fun Q => F Q - K * Q ^ 2 / 2) (cw1 Q + m ^ 3 * gee1 (m * Q) - K * Q) Q := fun Q hQ => by
      have h1 := (ggamma_top_bend (ne_of_gt hQ.1) (by rw [abs_of_pos hQ.1]; linarith [hQ.2])).1
      have h2 := (ggamma_tilted_bend (small Q hQ).1).1
      refine ((h1.add h2).sub (((hasDerivAt_pow 2 Q).const_mul K).div_const 2)).congr_deriv ?_
      push_cast; ring
    have d2 : ∀ Q ∈ Ioo 0 q, HasDerivAt (fun Q => cw1 Q + m ^ 3 * gee1 (m * Q) - K * Q) (cw2 Q + m ^ 4 * gee2 (m * Q) - K) Q := fun Q hQ => by
      have h1 := (ggamma_top_bend (ne_of_gt hQ.1) (by rw [abs_of_pos hQ.1]; linarith [hQ.2])).2.1
      have h2 := (ggamma_tilted_bend (small Q hQ).1).2.1
      exact ((h1.add h2).sub ((hasDerivAt_id Q).const_mul K)).congr_deriv (by ring)
    refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Ioo 0 q) (fun Q hQ => (d1 Q hQ).continuousAt.continuousWithinAt)
      (fun Q hQ => (d1 Q (interior_subset hQ)).hasDerivWithinAt) (fun Q hQ => (d2 Q (interior_subset hQ)).hasDerivWithinAt) fun Q hQ => ?_
    have hQ := interior_subset hQ
    have h1 := (ggamma_top_bend (ne_of_gt hQ.1) (by rw [abs_of_pos hQ.1]; linarith [hQ.2])).2.2
    have h2 := (ggamma_tilted_bend (small Q hQ).1).2.2
    have h3 := pow_le_pow_left₀ hQ.1.le hQ.2.le 4
    have h4 : max 1 (1 / (1 - m * Q) ^ 2) ≤ max 1 (1 / (1 - m * q) ^ 2) := by
      refine max_le (le_max_left _ _) ?_
      have p0 : 0 < 1 - m * q := by linarith
      rcases le_total m 0 with h | h
      · refine le_trans ?_ (le_max_left _ _)
        have : m * Q ≤ 0 := mul_nonpos_of_nonpos_of_nonneg h hQ.1.le
        rw [div_le_one (by nlinarith)]
        exact one_le_pow₀ (by linarith)
      · refine le_trans ?_ (le_max_right _ _)
        have : m * Q ≤ m * q := mul_le_mul_of_nonneg_left hQ.2.le h
        exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ p0.le (by linarith) 2)
    have h5 : m ^ 4 * gee2 (m * Q) ≤ 1 / 6 * M := by
      calc _ ≤ m ^ 4 * (1 / 6 * max 1 (1 / (1 - m * q) ^ 2)) := mul_le_mul_of_nonneg_left (h2.trans (by linarith)) (by positivity)
        _ = 1 / 6 * (m ^ 4 * max 1 (1 / (1 - m * q) ^ 2)) := by ring
        _ ≤ 1 / 6 * M := by linarith
    rw [hK]; linarith
  have three := past_two conc ha hb hθ hbc
  have u1 := up b hb w'
  have u2 := mul_le_mul_of_nonneg_left (up a ha w) hθ.le
  have e2 : K * b ^ 2 / 2 - K * c ^ 2 / 2 - θ * (K * c ^ 2 / 2 - K * a ^ 2 / 2) = K * ((b - c) * (b - a)) / 2 := by
    have hb' : b = c + θ * (c - a) := by linarith
    rw [hb']; ring
  rw [← at_c] at three
  linarith

lemma log_spread (hp : 0 < p.1) (hx : 0 < x.1) : log p.1 ≤ log x.1 + 1 / x.1 * (p.1 - x.1) := by
  have := log_le_sub_one_of_pos (div_pos hp hx)
  rw [log_div hp.ne' hx.ne'] at this
  have e : 1 / x.1 * (p.1 - x.1) = p.1 / x.1 - 1 := by field_simp
  linarith

lemma fine_of (hp : 0 < p.1) {l r : ℝ} (h : l < r) : Kind.Fine (wends p (.failedBetween l r)) .between := by
  show p.1 * l - p.2 < p.1 * r - p.2
  nlinarith

/-- One row, of any kind, at the shape `c` itself: below its tangent plane. -/
lemma row_plane {c : ℝ} (hc : 0 < c) {row : Row} (h : row.Legal) (hp : 0 < p.1) (hx : 0 < x.1) :
    term c row.known p ≤ term c row.known x + ((coef c x row.known).1 * (p.1 - x.1) + (coef c x row.known).2 * (p.2 - x.2)) := by
  obtain ⟨known, n⟩ := row
  rw [term_eq hp, term_eq hx]
  cases known with
  | failedAt y =>
    have h1 := log_spread hp hx
    have hx' : lam c (x.1 * y - x.2) * c < 1 := by
      have := one_sub_lam (w := x.1 * y - x.2) (ne_of_gt hc); have := exp_pos (c * (x.1 * y - x.2)); linarith
    have h2 := ggamma_tilted_highest (ne_of_gt hc) hx'
    have e : log (1 - lam c (x.1 * y - x.2) * c) / c = x.1 * y - x.2 := by
      rw [one_sub_lam (ne_of_gt hc), log_exp, mul_div_cancel_left₀ _ (ne_of_gt hc)]
    rw [e] at h2
    have h3 := h2.1 (p.1 * y - p.2)
    rw [← h2.2, ← fw_eq (ne_of_gt hc), ← fw_eq (ne_of_gt hc)] at h3
    simp only [coef]
    linarith
  | running y =>
    have := tangent (k := .running) hc (e := wends x (.running y)) (e' := wends p (.running y)) trivial trivial
    simp only [coef]; simp only [wends, slopes] at this ⊢
    linarith
  | failedBy y =>
    have := tangent (k := .failedBy) hc (e := wends x (.failedBy y)) (e' := wends p (.failedBy y)) trivial trivial
    simp only [coef]; simp only [wends, slopes] at this ⊢
    linarith
  | failedBetween l r =>
    have := tangent (k := .between) hc (fine_of hx h.2) (fine_of hp h.2)
    simp only [coef]; simp only [wends] at this ⊢
    linarith

/-- And at a shape `b` past it, seen from `a`. -/
lemma row_past {a b c θ : ℝ} (hq1 : q ≤ 1 / 4) (ha : a ∈ Ioo 0 q) (hb : b ∈ Ioo 0 q) (hc : c ∈ Ioo 0 q) (hθ : 0 < θ) (hbc : b - c = θ * (c - a))
    {row : Row} (h : row.Legal) (hp : 0 < p.1) (hx : 0 < x.1) (hM : RowBelow c x q M row.known) :
    term b row.known p ≤ term c row.known x + ((coef c x row.known).1 * (p.1 - x.1) + (coef c x row.known).2 * (p.2 - x.2)) +
      θ * (term c row.known x - term a row.known x) + (-1 / 6 + q ^ 4 / 12 + M / 6) * ((b - c) * (b - a)) / 2 := by
  obtain ⟨known, n⟩ := row
  rw [term_eq hp, term_eq hx, term_eq hx]
  cases known with
  | failedAt y =>
    have h1 := log_spread hp hx
    have h2 := failure_row (w' := p.1 * y - p.2) hq1 ha hb hc hθ hbc hM.1 hM.2
    simp only [coef]
    linarith
  | running y =>
    have := range_row (k := .running) hq1 ha hb hc hθ hbc (e := wends x (.running y)) (e' := wends p (.running y)) trivial rfl hM trivial
    simp only [coef]; simp only [wends, slopes] at this ⊢
    linarith
  | failedBy y =>
    have := range_row (k := .failedBy) hq1 ha hb hc hθ hbc (e := wends x (.failedBy y)) (e' := wends p (.failedBy y)) trivial rfl hM trivial
    simp only [coef]; simp only [wends, slopes] at this ⊢
    linarith
  | failedBetween l r =>
    have := range_row (k := .between) hq1 ha hb hc hθ hbc (fine_of hx h.2) rfl hM (fine_of hp h.2)
    simp only [coef]; simp only [wends] at this ⊢
    linarith

/-! ## All rows -/

/-- The log-likelihood of the member with the shape `Q`, any number, and the spread and place `p`: `ρ = 1 / sigma`, `a = mu / sigma`. -/
noncomputable def gl (rows : List Row) (Q : ℝ) (p : ℝ × ℝ) : ℝ := logLik rows (placed (ggLaw 0 1 Q) p.1 p.2)

lemma gl_eq (rows : List Row) (hQ : 0 < Q) (p : ℝ × ℝ) : gl rows Q p = (rows.map fun row => row.n * term Q row.known p).sum := by
  rw [gl, ← gw_eq hQ]; rfl

/-- The slopes of the log-likelihood. -/
noncomputable def coefs (rows : List Row) (c : ℝ) (x : ℝ × ℝ) : ℝ × ℝ :=
  ((rows.map fun row => row.n * (coef c x row.known).1).sum, (rows.map fun row => row.n * (coef c x row.known).2).sum)

/-- `K` of Theorem 5: `N (-1/6 + q⁴/12)` and a sixth of the rows' bounds. -/
noncomputable def bendK (rows : List Row) (q : ℝ) (M : Row → ℝ) : ℝ := total rows * (-1 / 6 + q ^ 4 / 12) + (rows.map fun row => row.n * M row).sum / 6

variable {rows : List Row}

lemma sum_linear (rows : List Row) (f g : Row → ℝ) (s t : ℝ) : (rows.map fun row => row.n * (f row * s + g row * t)).sum =
    (rows.map fun row => row.n * f row).sum * s + (rows.map fun row => row.n * g row).sum * t := by
  rw [← List.sum_map_mul_right, ← List.sum_map_mul_right, ← List.sum_map_add]
  exact congrArg List.sum (List.map_congr_left fun row _ => by ring)

lemma all_plane {c : ℝ} (hc : 0 < c) (h : ∀ row ∈ rows, row.Legal) (hp : 0 < p.1) (hx : 0 < x.1) :
    gl rows c p ≤ gl rows c x + ((coefs rows c x).1 * (p.1 - x.1) + (coefs rows c x).2 * (p.2 - x.2)) := by
  rw [gl_eq rows hc, gl_eq rows hc, coefs]
  simp only
  rw [← sum_linear, ← List.sum_map_add]
  refine List.sum_le_sum fun row hr => ?_
  have := mul_le_mul_of_nonneg_left (row_plane hc (h row hr) hp hx) (h row hr).1.le
  linarith

lemma all_past {a b c θ : ℝ} (hq1 : q ≤ 1 / 4) (ha : a ∈ Ioo 0 q) (hb : b ∈ Ioo 0 q) (hc : c ∈ Ioo 0 q) (hθ : 0 < θ) (hbc : b - c = θ * (c - a))
    (h : ∀ row ∈ rows, row.Legal) (hp : 0 < p.1) (hx : 0 < x.1) {M : Row → ℝ} (hM : ∀ row ∈ rows, RowBelow c x q (M row) row.known) :
    gl rows b p ≤ gl rows c x + ((coefs rows c x).1 * (p.1 - x.1) + (coefs rows c x).2 * (p.2 - x.2)) +
      θ * (gl rows c x - gl rows a x) + bendK rows q M * ((b - c) * (b - a)) / 2 := by
  have e : bendK rows q M * ((b - c) * (b - a)) / 2 =
      (rows.map fun row => row.n * ((-1 / 6 + q ^ 4 / 12 + M row / 6) * ((b - c) * (b - a)) / 2)).sum := by
    have e1 : ∀ row : Row, row.n * ((-1 / 6 + q ^ 4 / 12 + M row / 6) * ((b - c) * (b - a)) / 2) =
        row.n * ((-1 / 6 + q ^ 4 / 12) * ((b - c) * (b - a) / 2) + M row * ((b - c) * (b - a) / 12)) := fun row => by ring
    simp only [e1]
    rw [sum_linear, bendK, total, List.sum_map_mul_right]; ring
  rw [gl_eq rows hc.1, gl_eq rows hb.1, gl_eq rows ha.1, coefs, e]
  simp only
  have e2 : ∀ u v : ℝ, θ * (u - v) = θ * u + -θ * v := fun u v => by ring
  rw [← sum_linear, ← List.sum_map_add, e2, ← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add, ← List.sum_map_add,
    ← List.sum_map_add]
  refine List.sum_le_sum fun row hr => ?_
  have := mul_le_mul_of_nonneg_left (row_past hq1 ha hb hc hθ hbc (h row hr) hp hx (hM row hr)) (h row hr).1.le
  linarith

/-! ## Three points at the middle of a cell -/

/-- What Lemma 2 asks at the shape `c`: in the plane of the affine map `A` onto `(ρ, a)`, at three points `r v_j` with `ρ > 0`, the slope of the
log-likelihood is `-r v_j` but for an error of at most `η r`. -/
structure ThreePoints (rows : List Row) (c : ℝ) (A : EuclideanSpace ℝ (Fin 2) ≃ᵃ[ℝ] ℝ × ℝ) (r η : ℝ) : Prop where
  hr : 0 ≤ r
  hη : η ≤ 1 / 2
  places : ∀ j, 0 < (A (r • third j)).1
  slopes : ∀ j, ∃ e : EuclideanSpace ℝ (Fin 2), ‖e‖ ≤ η * r ∧
    HasFDerivAt (fun x => gl rows c (A x)) (innerSL ℝ (-(r • third j) + e)) (r • third j)

/-- Then for every point the plane at one of the three is at most `r² (1 + η)` above the value at that one. -/
lemma plane_le {c : ℝ} (hc : 0 < c) (h : ∀ row ∈ rows, row.Legal) {A : EuclideanSpace ℝ (Fin 2) ≃ᵃ[ℝ] ℝ × ℝ} {r η : ℝ}
    (T : ThreePoints rows c A r η) (p : ℝ × ℝ) : ∃ j,
      (coefs rows c (A (r • third j))).1 * (p.1 - (A (r • third j)).1) + (coefs rows c (A (r • third j))).2 * (p.2 - (A (r • third j)).2) ≤
        r ^ 2 * (1 + η) := by
  obtain ⟨j, hj⟩ := third_cover (A.symm p)
  refine ⟨j, ?_⟩
  obtain ⟨e, he, hd⟩ := T.slopes j
  set v := third j with hv
  set z := A.symm p with hz
  set x := A (r • v) with hx
  set k := coefs rows c x with hk
  -- the plane, as a linear map
  let L : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ := LinearMap.toContinuousLinearMap
    ((k.1 • LinearMap.fst ℝ ℝ ℝ + k.2 • LinearMap.snd ℝ ℝ ℝ).comp A.linear.toLinearMap)
  have hL : ∀ y, L (y - r • v) = k.1 * ((A y).1 - x.1) + k.2 * ((A y).2 - x.2) := by
    intro y
    have e1 : A.linear (y - r • v) = A y - x := by
      have := A.toAffineMap.linearMap_vsub y (r • v)
      rw [vsub_eq_sub, vsub_eq_sub] at this
      exact this
    show k.1 • (A.linear (y - r • v)).1 + k.2 • (A.linear (y - r • v)).2 = _
    rw [e1]; simp only [smul_eq_mul, Prod.fst_sub, Prod.snd_sub]
  -- it is the slope
  have same : innerSL ℝ (-(r • v) + e) = L := by
    have cont : Continuous fun y => A y := A.toAffineMap.continuous_of_finiteDimensional
    have near : ∀ᶠ y in 𝓝 (r • v), 0 < (A y).1 :=
      (continuous_fst.comp cont).continuousAt.eventually (lt_mem_nhds (T.places j))
    have hmax : IsLocalMax (fun y => gl rows c (A y) - L y) (r • v) := by
      filter_upwards [near] with y hy
      have h1 := all_plane hc h hy (T.places j)
      have h2 := hL y
      rw [map_sub] at h2
      linarith
    have := hmax.hasFDerivAt_eq_zero (hd.sub L.hasFDerivAt)
    exact sub_eq_zero.1 this
  have e1 := hL z
  rw [← same, innerSL_apply_apply, hz, A.apply_symm_apply] at e1
  rw [← e1, ← hz]
  have hv1 : ‖v‖ = 1 := third_norm j
  have h1 : ⟪e, z⟫ ≤ η * r * ‖z‖ := (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right he (norm_nonneg _))
  have h2 : -⟪e, v⟫ ≤ η * r := by
    have := abs_real_inner_le_norm e v
    rw [hv1, mul_one] at this
    linarith [neg_abs_le ⟪e, v⟫]
  have h3 : ⟪v, v⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hv1]; norm_num
  have hr := T.hr
  have hη := T.hη
  simp only [inner_add_left, inner_neg_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right, h3]
  have h4 : 0 ≤ r * (⟪v, z⟫ - ‖z‖ / 2) := mul_nonneg hr (by linarith)
  have h5 : 0 ≤ (1 / 2 - η) * (r * ‖z‖) := mul_nonneg (by linarith) (mul_nonneg hr (norm_nonneg _))
  have h6 : 0 ≤ r * (η * r + ⟪e, v⟫) := mul_nonneg hr (by linarith)
  nlinarith

/-- **Theorem 5** of larger_families.rst. At the shape `c` there are the three points `x_j` of Lemma 2, with their rows' slopes held; `a` and `b` are
shapes on the two sides of `c`, all above 0 and below `q ≤ 1/4`, and `b - c = θ (c - a)`. Then every member with the shape `b` is, for one of
the three, at most `ℓ(c, x_j) + θ (ℓ(c, x_j) - ℓ(a, x_j)) + K_j (b - c)(b - a) / 2 + r² (1 + η)`. -/
theorem ggamma_near_normal {a b c θ : ℝ} (hq1 : q ≤ 1 / 4) (ha : a ∈ Ioo 0 q) (hb : b ∈ Ioo 0 q) (hc : c ∈ Ioo 0 q) (hθ : 0 < θ)
    (hbc : b - c = θ * (c - a)) (h : ∀ row ∈ rows, row.Legal) {A : EuclideanSpace ℝ (Fin 2) ≃ᵃ[ℝ] ℝ × ℝ} {r η : ℝ}
    (T : ThreePoints rows c A r η) {M : Fin 3 → Row → ℝ} (hM : ∀ j, ∀ row ∈ rows, RowBelow c (A (r • third j)) q (M j row) row.known)
    (hp : 0 < p.1) : ∃ j, gl rows b p ≤ gl rows c (A (r • third j)) + θ * (gl rows c (A (r • third j)) - gl rows a (A (r • third j))) +
      bendK rows q (M j) * ((b - c) * (b - a)) / 2 + r ^ 2 * (1 + η) := by
  obtain ⟨j, hj⟩ := plane_le hc.1 h T p
  refine ⟨j, ?_⟩
  have := all_past hq1 ha hb hc hθ hbc h hp (T.places j) (hM j)
  linarith

end Surpyval.LargerFamiliesNearNormal

#print axioms Surpyval.LargerFamiliesNearNormal.ggamma_near_normal
