import SurpyvalProofs.SolvedManyPeaksTops
import SurpyvalProofs.SolvedManyPeaksStart
import SurpyvalProofs.CountingPeaksRidgeBest

/-!
# A ceiling on the ridge

**Theorem 10** of `docs/proofs/counting_peaks.rst`, for the rows of a Weibull of every kind in every window. `k` is the factor of the hazard `k e ^ (b y)` on the log of the age, `φ` its log, and `lineK φ₀ φ₁ m b = e ^ (φ₀ + φ₁ (b - m))` the line. `lineSum rows φ₁` is the page's `D`, and
`rateSum` its `ℓ_φ`. `highest rows b` is `ℓ*(b)`: the least upper bound over all rates, so the limit as the rate goes to 0 where there is no best.

* `ridge_ceiling`: the bound `U`.
* `ridge_ceiling_near`: if the bounds `W` and `S±` are off by no more than a constant times `h ^ 2` and `φ₀` is best at `m`, then there is an `f` for which `U` is above the highest value on the piece by no more than a constant times `h ^ 2`. The constant holds for all pieces
  near a shape with a best rate above 0, and all lines with a slope up to a given one. The rows need no more than that one of them says something.

The same for a Gompertz, and so at shapes of any sign, is in `CountingPeaksRidgeGompertz.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksRidge

open SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksCeiling SolvedManyPeaksRanges SolvedManyPeaksRate SolvedManyPeaksStart

variable {rows : List Row}

/-- **Theorem 10** of counting_peaks.rst. `W` is at least `ℓ(m, φ₀) + D(ξ) (b - m)` for all `ξ` and `b` of the piece, each by itself, and `S⁺`, `S⁻` at least the slope in `φ` on the line and minus that. If for some `f > 0` the slope is below 0 at `φ(b) + f` all over the piece, then
`ℓ* ≤ W + max (S⁺ (e ^ f - 1)) (S⁻ κ)` there, with `κ = 1`, or `κ = 1 - e ^ (-f)` if the slope is above 0 at `φ(b) - f` all over it. -/
theorem ridge_ceiling (h : ∀ row ∈ rows, row.Legal) {u v m φ₀ φ₁ W Sp Sm f κ : ℝ} (hu : 0 < u) (hm : m ∈ Icc u v)
    (hW : ∀ ξ ∈ Icc u v, ∀ b ∈ Icc u v, (sumRows rows fun row => row.valueAt m (exp φ₀)) + lineSum rows φ₁ ξ (lineK φ₀ φ₁ m ξ) * (b - m) ≤ W)
    (hSp : ∀ b ∈ Icc u v, rateSum rows b (lineK φ₀ φ₁ m b) ≤ Sp) (hSm : ∀ b ∈ Icc u v, -rateSum rows b (lineK φ₀ φ₁ m b) ≤ Sm) (hSp0 : 0 ≤ Sp) (hSm0 : 0 ≤ Sm) (hf : 0 < f)
    (up : ∀ b ∈ Icc u v, rateSum rows b (exp f * lineK φ₀ φ₁ m b) < 0) (hκ : κ = 1 ∨ κ = 1 - exp (-f) ∧ ∀ b ∈ Icc u v, 0 < rateSum rows b (exp (-f) * lineK φ₀ φ₁ m b)) :
    ∀ b ∈ Icc u v, highest rows b ≤ W + max (Sp * (exp f - 1)) (Sm * κ) := by
  intro b hb
  have b0 := hu.trans_le hb.1
  have k0 := lineK_pos φ₀ φ₁ m b
  set k := lineK φ₀ φ₁ m b with hk
  -- on the line
  have line : (sumRows rows fun row => row.valueAt b k) ≤ W := by
    obtain ⟨ξ, hξ, e⟩ := mean_step (convex_Icc u v) (g := fun b => sumRows rows fun row => row.valueAt b (lineK φ₀ φ₁ m b)) (g' := fun b => lineSum rows φ₁ b (lineK φ₀ φ₁ m b))
      (fun x hx => hasDeriv_sumRows (F := fun row b => row.valueAt b (lineK φ₀ φ₁ m b)) (F' := fun row b => row.alongLine φ₁ b (lineK φ₀ φ₁ m b)) fun row hr =>
        Row.hasDeriv_valueAt (h row hr) (hasDeriv_lineK φ₀ φ₁ m x) (lineK_pos _ _ _ _) (hu.trans_le hx.1)) hm hb
    have em : lineK φ₀ φ₁ m m = exp φ₀ := by simp [lineK]
    rw [em] at e
    have := hW ξ hξ b hb
    linarith
  -- in the rate
  have conc := conc_rate h b0 k0
  have d : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.valueAt b (x * k)) (rateSum rows b (x * k) / x) x := fun x hx => by
    refine (hasDeriv_sumRows (F := fun row x => row.valueAt b (x * k)) (F' := fun row x => row.inRate b (x * k) / x) fun row hr => (Row.hasDeriv_rate (h row hr) b0 k0 hx).1).congr_deriv ?_
    unfold rateSum sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
  set g := fun x => sumRows rows fun row => row.valueAt b (x * k) with hg
  have g1 : g 1 ≤ W := by simpa [hg] using line
  have t1 : ∀ y, 0 < y → g y ≤ g 1 + rateSum rows b k * (y - 1) := fun y hy => by
    have := tangent_above conc one_pos hy (d 1 one_pos)
    rwa [one_mul, div_one] at this
  have far : ∀ y, 0 < y → g y ≤ W + max (Sp * (exp f - 1)) (Sm * κ) := fun y hy => by
    have ef : 1 < exp f := one_lt_exp_iff.mpr hf
    have rise : ∀ y, 1 ≤ y → y ≤ exp f → g y ≤ W + Sp * (exp f - 1) := fun y h1 h2 => by
      have a := t1 y (by linarith)
      have b1 : rateSum rows b k * (y - 1) ≤ Sp * (y - 1) := mul_le_mul_of_nonneg_right (hSp b hb) (by linarith)
      have b2 : Sp * (y - 1) ≤ Sp * (exp f - 1) := mul_le_mul_of_nonneg_left (by linarith) hSp0
      linarith
    have low : ∀ y, 0 < y → y ≤ 1 → g y ≤ W + Sm * (1 - y) := fun y h0 h1 => by
      have a := t1 y h0
      have b1 : -rateSum rows b k * (1 - y) ≤ Sm * (1 - y) := mul_le_mul_of_nonneg_right (hSm b hb) (by linarith)
      linarith
    rcases le_total y 1 with h1 | h1
    · refine le_trans ?_ (add_le_add_right (le_max_right _ _) W)
      rcases hκ with rfl | ⟨rfl, down⟩
      · have := low y hy h1
        have : Sm * (1 - y) ≤ Sm * 1 := mul_le_mul_of_nonneg_left (by linarith) hSm0
        linarith
      · have e0 := exp_pos (-f)
        have e1 : exp (-f) ≤ 1 := exp_le_one_iff.mpr (by linarith)
        rcases le_total (exp (-f)) y with h2 | h2
        · have := low y hy h1
          have : Sm * (1 - y) ≤ Sm * (1 - exp (-f)) := mul_le_mul_of_nonneg_left (by linarith) hSm0
          linarith
        · have a := tangent_above conc e0 hy (d _ e0)
          have b1 : rateSum rows b (exp (-f) * k) / exp (-f) * (y - exp (-f)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (div_pos (down b hb) e0).le (by linarith)
          have := low _ e0 e1
          linarith
    · refine le_trans ?_ (add_le_add_right (le_max_left _ _) W)
      rcases le_total y (exp f) with h2 | h2
      · exact rise y h1 h2
      · have e0 := exp_pos f
        have a := tangent_above conc e0 hy (d _ e0)
        have b1 : rateSum rows b (exp f * k) / exp f * (y - exp f) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (div_neg_of_neg_of_pos (up b hb) e0).le (by linarith)
        have := rise _ ef.le le_rfl
        linarith
  refine SolvedManyPeaksStart.highest_le h b0 fun k' hk' => ?_
  have := far (k' / k) (div_pos hk' k0)
  simp only [hg] at this
  rwa [div_mul_cancel₀ _ k0.ne'] at this

/-- The three parts of the bound, each of the order `w ^ 2`. -/
lemma three_parts {W M Sp Sm Λ A E K w f : ℝ} (hA : 0 ≤ A) (hΛ : 0 < Λ) (hE : 0 < E) (w0 : 0 < w) (w1 : w ≤ 1) (hf : f = E * w) (hf1 : f ≤ 1) (a1 : W ≤ M + K * w ^ 2 + A * w ^ 2) (a2 : Sp ≤ Λ * w + A * w ^ 2) (a3 : Sm ≤ Λ * w + A * w ^ 2) :
    W + max (Sp * (exp f - 1)) (Sm * (1 - exp (-f))) ≤ M + (K + A + 2 * (Λ + A) * E) * w ^ 2 := by
  have f0 : 0 < f := by rw [hf]; positivity
  have w3 : w ^ 2 ≤ w := by nlinarith
  have a4 : Λ * w + A * w ^ 2 ≤ (Λ + A) * w := by nlinarith
  have f1 : exp f - 1 ≤ 2 * f := by
    have := abs_exp_sub_one_le (x := f) (by rw [abs_of_pos f0]; exact hf1)
    rw [abs_of_pos f0] at this; exact (le_abs_self _).trans this
  have f2 : 0 ≤ exp f - 1 := by linarith [add_one_le_exp f]
  have f3 : 1 - exp (-f) ≤ 2 * f := by linarith [add_one_le_exp (-f)]
  have f4 : 0 ≤ 1 - exp (-f) := by linarith [exp_le_one_iff.mpr (show -f ≤ 0 by linarith)]
  have q0 : 0 ≤ (Λ + A) * w := by positivity
  have top : ∀ {s g : ℝ}, s ≤ Λ * w + A * w ^ 2 → 0 ≤ g → g ≤ 2 * f → s * g ≤ 2 * (Λ + A) * E * w ^ 2 := fun {s g} h1 h2 h3 => by
    calc s * g ≤ (Λ + A) * w * g := mul_le_mul_of_nonneg_right (h1.trans a4) h2
      _ ≤ (Λ + A) * w * (2 * f) := mul_le_mul_of_nonneg_left h3 q0
      _ = _ := by rw [hf]; ring
  have := max_le (top a2 f2 f1) (top a3 f4 f3)
  linarith

/-- The least number `W` is above the highest value on the piece by the order `w ^ 2`: `B` bounds the slope of `D` along the line. -/
lemma line_least (h : ∀ row ∈ rows, row.Legal) {u v m φ₀ φ₁ B M : ℝ} (hu : 0 < u) (hm : m ∈ Icc u v) (hB : ∀ b ∈ Icc u v, |sumRows rows fun row => row.bendsAlong φ₁ b (lineK φ₀ φ₁ m b)| ≤ B) (below : ∀ b ∈ Icc u v, (sumRows rows fun row => row.valueAt b (lineK φ₀ φ₁ m b)) ≤ highest rows b) (hM : ∀ b ∈ Icc u v, highest rows b ≤ M) :
    ∀ ξ ∈ Icc u v, ∀ b ∈ Icc u v, (sumRows rows fun row => row.valueAt m (exp φ₀)) + lineSum rows φ₁ ξ (lineK φ₀ φ₁ m ξ) * (b - m) ≤ M + B * (v - u) ^ 2 := by
  intro ξ hξ b hb
  have pos : ∀ b ∈ Icc u v, 0 < b := fun b hb => hu.trans_le hb.1
  have w0 : 0 ≤ v - u := by linarith [hb.1, hb.2]
  have B0 : 0 ≤ B := (abs_nonneg _).trans (hB m hm)
  have dist : ∀ b ∈ Icc u v, ∀ b' ∈ Icc u v, |b - b'| ≤ v - u := fun b hb b' hb' => abs_le.mpr ⟨by linarith [hb.1, hb'.2], by linarith [hb.2, hb'.1]⟩
  have hd : ∀ x ∈ Icc u v, HasDerivAt (fun b => sumRows rows fun row => row.valueAt b (lineK φ₀ φ₁ m b)) (lineSum rows φ₁ x (lineK φ₀ φ₁ m x)) x := fun x hx =>
    hasDeriv_sumRows (F := fun row b => row.valueAt b (lineK φ₀ φ₁ m b)) (F' := fun row b => row.alongLine φ₁ b (lineK φ₀ φ₁ m b)) fun row hr => Row.hasDeriv_valueAt (h row hr) (hasDeriv_lineK φ₀ φ₁ m x) (lineK_pos _ _ _ _) (pos x hx)
  obtain ⟨ζ, hζ, e⟩ := mean_step (convex_Icc u v) hd hm hb
  have em : lineK φ₀ φ₁ m m = exp φ₀ := by simp [lineK]
  rw [em] at e
  have gb := (below b hb).trans (hM b hb)
  have mv := moves_by (g := fun b => lineSum rows φ₁ b (lineK φ₀ φ₁ m b)) (g' := fun b => sumRows rows fun row => row.bendsAlong φ₁ b (lineK φ₀ φ₁ m b))
    (fun x hx => hasDeriv_sumRows (F := fun row b => row.alongLine φ₁ b (lineK φ₀ φ₁ m b)) (F' := fun row b => row.bendsAlong φ₁ b (lineK φ₀ φ₁ m b)) fun row hr => Row.hasDeriv_alongLine (h row hr) (hasDeriv_lineK φ₀ φ₁ m x) (lineK_pos _ _ _ _) (pos x hx)) hB hζ hξ
  have mv2 := mv.trans (mul_le_mul_of_nonneg_left (dist ξ hξ ζ hζ) B0)
  have mv3 : (lineSum rows φ₁ ξ (lineK φ₀ φ₁ m ξ) - lineSum rows φ₁ ζ (lineK φ₀ φ₁ m ζ)) * (b - m) ≤ B * (v - u) * (v - u) := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul]; exact mul_le_mul mv2 (dist b hb m hm) (abs_nonneg _) (by positivity)
  have e2 : B * (v - u) * (v - u) = B * (v - u) ^ 2 := by ring
  linarith

/-- **Theorem 10** of counting_peaks.rst, its last claim. `a` is a shape with a best rate above 0, some row says something, `Φ` is a bound for the slopes of the lines and `A` the constant by which the bounds may be off. Then there is a constant `C` such that for every short enough piece near `a`, of the length `h`, every `m`
in it with the best `φ₀` there and every line through it: if `W` and `S±` are off by at most `A h ^ 2` from the least that Theorem 10 allows, there is an `f` with both conditions, and `U` is above the highest value of `ℓ*` on the piece by at most `C h ^ 2`. -/
theorem ridge_ceiling_near (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {a c₀ : ℝ} (ha : 0 < a) (h0 : rateSum rows a (exp c₀) = 0) {Φ A : ℝ} (hΦ : 0 ≤ Φ) (hA : 0 ≤ A) :
    ∃ δ > 0, ∃ C ≥ 0, ∀ u v m φ₀ φ₁ W Sp Sm, a - δ < u → u < v → v < a + δ → m ∈ Icc u v → |φ₁| ≤ Φ → rateSum rows m (exp φ₀) = 0 →
      (∀ W', (∀ ξ ∈ Icc u v, ∀ b ∈ Icc u v, (sumRows rows fun row => row.valueAt m (exp φ₀)) + lineSum rows φ₁ ξ (lineK φ₀ φ₁ m ξ) * (b - m) ≤ W') → W ≤ W' + A * (v - u) ^ 2) →
      (∀ s, 0 ≤ s → (∀ b ∈ Icc u v, rateSum rows b (lineK φ₀ φ₁ m b) ≤ s) → Sp ≤ s + A * (v - u) ^ 2) → (∀ s, 0 ≤ s → (∀ b ∈ Icc u v, -rateSum rows b (lineK φ₀ φ₁ m b) ≤ s) → Sm ≤ s + A * (v - u) ^ 2) →
      ∃ f > 0, (∀ b ∈ Icc u v, rateSum rows b (exp f * lineK φ₀ φ₁ m b) < 0) ∧ (∀ b ∈ Icc u v, 0 < rateSum rows b (exp (-f) * lineK φ₀ φ₁ m b)) ∧
        ∀ M, (∀ b ∈ Icc u v, highest rows b ≤ M) → W + max (Sp * (exp f - 1)) (Sm * (1 - exp (-f))) ≤ M + C * (v - u) ^ 2 := by
  -- the numbers near the point
  set μ := bendSum rows a (exp c₀) / 2 with hμd
  have μ0 : 0 < μ := half_pos (CountingPeaksRidgeBest.best_bends h hs ha (exp_pos _) h0)
  set T := |sumRows rows fun row => row.inRateMoves 0 a (exp c₀)| + |sumRows rows fun row => row.bendsAlong 0 a (exp c₀)| + |sumRows rows fun row => row.rateTwice a (exp c₀)| + 1 with hT
  have tw : (sumRows rows fun row => row.rateTwice a (exp c₀)) = -(2 * μ) := by rw [twice_sum ha h (exp_pos _), h0, hμd]; ring
  have T0 : 0 < T := by positivity
  have n1 := (near_moves (b := a) (c := c₀) ha h 0).abs.eventually (gt_mem_nhds (show |sumRows rows fun row => row.inRateMoves 0 a (exp c₀)| < T by rw [hT]; linarith [abs_nonneg (sumRows rows fun row => row.bendsAlong 0 a (exp c₀)), abs_nonneg (sumRows rows fun row => row.rateTwice a (exp c₀))]))
  have n2 := (near_bends (b := a) (c := c₀) ha h 0).abs.eventually (gt_mem_nhds (show |sumRows rows fun row => row.bendsAlong 0 a (exp c₀)| < T by rw [hT]; linarith [abs_nonneg (sumRows rows fun row => row.inRateMoves 0 a (exp c₀)), abs_nonneg (sumRows rows fun row => row.rateTwice a (exp c₀))]))
  have n3 := (near_twice (b := a) (c := c₀) ha h).abs.eventually (gt_mem_nhds (show |sumRows rows fun row => row.rateTwice a (exp c₀)| < T by rw [hT]; linarith [abs_nonneg (sumRows rows fun row => row.inRateMoves 0 a (exp c₀)), abs_nonneg (sumRows rows fun row => row.bendsAlong 0 a (exp c₀))]))
  have n4 := (near_twice (b := a) (c := c₀) ha h).eventually (gt_mem_nhds (show (sumRows rows fun row => row.rateTwice a (exp c₀)) < -μ by rw [tw]; linarith))
  obtain ⟨r, hr, box'⟩ := box (P := fun b c => |sumRows rows fun row => row.inRateMoves 0 b (exp c)| < T ∧ |sumRows rows fun row => row.bendsAlong 0 b (exp c)| < T ∧ |sumRows rows fun row => row.rateTwice b (exp c)| < T ∧ (sumRows rows fun row => row.rateTwice b (exp c)) < -μ)
    (n1.and (n2.and (n3.and n4)))
  -- the slope in the log of the rate falls
  have falls : ∀ b, 0 < b → |b - a| < r → ∀ c c', |c - c₀| < r → |c' - c₀| < r → c ≤ c' → rateSum rows b (exp c') ≤ rateSum rows b (exp c) - μ * (c' - c) := fun b b0 hb c c' hc hc' hcc => by
    have hd : ∀ x ∈ Icc c c', HasDerivAt (fun x => rateSum rows b (exp x)) (sumRows rows fun row => row.rateTwice b (exp x)) x := fun x _ =>
      hasDeriv_sumRows (F := fun row x => row.inRate b (exp x)) (F' := fun row x => row.rateTwice b (exp x)) fun row hr => hasDeriv_inRate_log (h row hr) b0 (exp_pos x) rfl
    obtain ⟨z, hz, e⟩ := mean_step (convex_Icc c c') hd (left_mem_Icc.mpr hcc) (right_mem_Icc.mpr hcc)
    have zin : |z - c₀| < r := abs_lt.mpr ⟨by linarith [(abs_lt.mp hc).1, hz.1], by linarith [(abs_lt.mp hc').2, hz.2]⟩
    have := (box' b z hb zin).2.2.2
    have := mul_le_mul_of_nonneg_right this.le (sub_nonneg.mpr hcc)
    linarith
  -- the best rate at `m` is near
  set ρ := r / 4 with hρ
  have ρ0 : 0 < ρ := by rw [hρ]; linarith
  have self : |a - a| < r := by simpa using hr
  have at_c : |c₀ - c₀| < r := by simpa using hr
  have at_p : |c₀ + ρ - c₀| < r := by rw [add_sub_cancel_left, abs_of_pos ρ0]; linarith
  have at_m : |c₀ - ρ - c₀| < r := by rw [sub_sub_cancel_left, abs_neg, abs_of_pos ρ0]; linarith
  have s1 : rateSum rows a (exp (c₀ + ρ)) < 0 := by
    have := falls a ha self c₀ (c₀ + ρ) at_c at_p (by linarith)
    rw [h0] at this; nlinarith
  have s2 : 0 < rateSum rows a (exp (c₀ - ρ)) := by
    have := falls a ha self (c₀ - ρ) c₀ at_m at_c (by linarith)
    rw [h0] at this; nlinarith
  have cS : ∀ c, ContinuousAt (fun b => rateSum rows b (exp c)) a := fun c => ContinuousAt.comp (f := fun b : ℝ => (b, c)) (x := a) (near_rate (c := c) ha h) (by fun_prop)
  obtain ⟨δ₁, hδ₁, near⟩ := Metric.eventually_nhds_iff.mp (((cS (c₀ + ρ)).eventually (gt_mem_nhds s1)).and ((cS (c₀ - ρ)).eventually (lt_mem_nhds s2)))
  set Λ := T * (1 + Φ) with hΛ
  have Λ0 : 0 < Λ := by positivity
  set E := Λ / μ + 1 with hE
  have E0 : 0 < E := by positivity
  set δ := min (min δ₁ (a / 2)) (min (r / 2) (min (1 / 2) (min (r / (8 * (Φ + 1))) (min (r / (8 * E)) (1 / (2 * E)))))) with hδ
  refine ⟨δ, by positivity, T * (1 + Φ) ^ 2 + A + 2 * (Λ + A) * E, by positivity, fun u v m φ₀ φ₁ W Sp Sm hu huv hv hm hφ₁ hbest hW hSp hSm => ?_⟩
  have d1 : δ ≤ δ₁ := (min_le_left _ _).trans (min_le_left _ _)
  have d2 : δ ≤ a / 2 := (min_le_left _ _).trans (min_le_right _ _)
  have d3 : δ ≤ r / 2 := (min_le_right _ _).trans (min_le_left _ _)
  have d4 : δ ≤ 1 / 2 := (min_le_right _ _).trans ((min_le_right _ _).trans (min_le_left _ _))
  have d5 : δ ≤ r / (8 * (Φ + 1)) := (min_le_right _ _).trans ((min_le_right _ _).trans ((min_le_right _ _).trans (min_le_left _ _)))
  have d6 : δ ≤ r / (8 * E) := (min_le_right _ _).trans ((min_le_right _ _).trans ((min_le_right _ _).trans ((min_le_right _ _).trans (min_le_left _ _))))
  have d7 : δ ≤ 1 / (2 * E) := (min_le_right _ _).trans ((min_le_right _ _).trans ((min_le_right _ _).trans ((min_le_right _ _).trans (min_le_right _ _))))
  set w := v - u with hw
  have w0 : 0 < w := sub_pos.mpr huv
  have w2 : w < 2 * δ := by rw [hw]; linarith
  have w1 : w ≤ 1 := by linarith
  have wΦ : Φ * w ≤ r / 4 := by
    have : 2 * δ * (Φ + 1) ≤ r / 4 := by rw [le_div_iff₀ (by positivity)] at d5; linarith
    nlinarith
  have wE : E * w ≤ r / 4 := by
    have : 2 * δ * E ≤ r / 4 := by rw [le_div_iff₀ (by positivity)] at d6; linarith
    nlinarith
  have wE1 : E * w ≤ 1 := by
    have : 2 * δ * E ≤ 1 := by rw [le_div_iff₀ (by positivity)] at d7; linarith
    nlinarith
  have u0 : 0 < u := by linarith
  have inb : ∀ b ∈ Icc u v, |b - a| < δ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have pos : ∀ b ∈ Icc u v, 0 < b := fun b hb => u0.trans_le hb.1
  have inr : ∀ b ∈ Icc u v, |b - a| < r := fun b hb => (inb b hb).trans_le (by linarith)
  have dist : ∀ b ∈ Icc u v, ∀ b' ∈ Icc u v, |b - b'| ≤ w := fun b hb b' hb' => abs_le.mpr ⟨by rw [hw]; linarith [hb.1, hb'.2], by rw [hw]; linarith [hb.2, hb'.1]⟩
  have best := best_rate h hs (pos m hm) hbest
  have φ₀in : |φ₀ - c₀| ≤ ρ := by
    obtain ⟨g1, g2⟩ := near (y := m) (by rw [Real.dist_eq]; exact (inb m hm).trans_le d1)
    refine abs_le.mpr ⟨?_, ?_⟩
    · by_contra hc
      exact absurd (best.2.2 _ (show φ₀ < c₀ - ρ by linarith [not_le.mp hc])) (not_lt.mpr g2.le)
    · by_contra hc
      exact absurd (best.2.1 _ (show c₀ + ρ < φ₀ by linarith [not_le.mp hc])) (not_lt.mpr g1.le)
  set line : ℝ → ℝ := fun b => φ₀ + φ₁ * (b - m) with hline
  have eL : ∀ b, lineK φ₀ φ₁ m b = exp (line b) := fun b => rfl
  have linein : ∀ b ∈ Icc u v, |line b - c₀| ≤ r / 2 := fun b hb => by
    have e : line b - c₀ = (φ₀ - c₀) + φ₁ * (b - m) := by rw [hline]; ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have : |φ₁| * |b - m| ≤ Φ * w := mul_le_mul hφ₁ (dist b hb m hm) (abs_nonneg _) hΦ
    linarith
  have boxL : ∀ b ∈ Icc u v, |line b - c₀| < r := fun b hb => (linein b hb).trans_lt (by linarith)
  have turnM : ∀ b k, (sumRows rows fun row => row.inRateMoves φ₁ b k) = (sumRows rows fun row => row.inRateMoves 0 b k) + φ₁ * sumRows rows fun row => row.rateTwice b k := fun b k => by
    rw [← sumRows_scaled, ← sumRows_add]; exact sumRows_congr fun row _ => by rw [← turn_moves, zero_add]
  have turnB : ∀ b k, (sumRows rows fun row => row.bendsAlong φ₁ b k) = (sumRows rows fun row => row.bendsAlong 0 b k) + 2 * φ₁ * (sumRows rows fun row => row.inRateMoves 0 b k) + φ₁ ^ 2 * sumRows rows fun row => row.rateTwice b k := fun b k => by
    rw [← sumRows_scaled, ← sumRows_scaled, ← sumRows_add, ← sumRows_add]; exact sumRows_congr fun row _ => by rw [← turn_bends, zero_add]
  have most : ∀ b ∈ Icc u v, |sumRows rows fun row => row.inRateMoves φ₁ b (lineK φ₀ φ₁ m b)| ≤ Λ ∧ |sumRows rows fun row => row.bendsAlong φ₁ b (lineK φ₀ φ₁ m b)| ≤ T * (1 + Φ) ^ 2 := fun b hb => by
    obtain ⟨g1, g2, g3, -⟩ := box' b (line b) (inr b hb) (boxL b hb)
    rw [eL, turnM, turnB]
    have p1 : |φ₁ * sumRows rows fun row => row.rateTwice b (exp (line b))| ≤ Φ * T := by rw [abs_mul]; exact mul_le_mul hφ₁ g3.le (abs_nonneg _) hΦ
    have p2 : |2 * φ₁ * sumRows rows fun row => row.inRateMoves 0 b (exp (line b))| ≤ 2 * Φ * T := by
      rw [abs_mul, abs_mul, abs_two]; exact mul_le_mul (by linarith) g1.le (abs_nonneg _) (by positivity)
    have p3 : |φ₁ ^ 2 * sumRows rows fun row => row.rateTwice b (exp (line b))| ≤ Φ ^ 2 * T := by
      rw [abs_mul, abs_pow]; exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) hφ₁ 2) g3.le (abs_nonneg _) (by positivity)
    constructor
    · refine (abs_add_le _ _).trans ?_
      rw [hΛ]; linarith
    · refine (abs_add_le _ _).trans ((add_le_add (abs_add_le _ _) le_rfl).trans ?_)
      have : T * (1 + Φ) ^ 2 = T + 2 * Φ * T + Φ ^ 2 * T := by ring
      rw [this]; linarith
  -- the slope in the rate on the line
  have hS : ∀ b ∈ Icc u v, |rateSum rows b (lineK φ₀ φ₁ m b)| ≤ Λ * w := fun b hb => by
    have := moves_by (g := fun b => rateSum rows b (lineK φ₀ φ₁ m b)) (g' := fun b => sumRows rows fun row => row.inRateMoves φ₁ b (lineK φ₀ φ₁ m b))
      (fun x hx => hasDeriv_sumRows (F := fun row b => row.inRate b (lineK φ₀ φ₁ m b)) (F' := fun row b => row.inRateMoves φ₁ b (lineK φ₀ φ₁ m b)) fun row hr => Row.hasDeriv_inRate (h row hr) (hasDeriv_lineK φ₀ φ₁ m x) (lineK_pos _ _ _ _) (pos x hx))
      (fun x hx => (most x hx).1) hm hb
    have em : lineK φ₀ φ₁ m m = exp φ₀ := by simp [lineK]
    simp only [em, hbest, sub_zero] at this
    exact this.trans (mul_le_mul_of_nonneg_left (dist b hb m hm) Λ0.le)
  set f := E * w with hf
  have f0 : 0 < f := by positivity
  have μE : μ * f = Λ * w + μ * w := by rw [hf, hE]; field_simp
  have infp : ∀ b ∈ Icc u v, |line b + f - c₀| < r := fun b hb => by have := abs_le.mp (linein b hb); exact abs_lt.mpr ⟨by linarith, by linarith⟩
  have infm : ∀ b ∈ Icc u v, |line b - f - c₀| < r := fun b hb => by have := abs_le.mp (linein b hb); exact abs_lt.mpr ⟨by linarith, by linarith⟩
  have up : ∀ b ∈ Icc u v, rateSum rows b (exp f * lineK φ₀ φ₁ m b) < 0 := fun b hb => by
    rw [eL, ← exp_add, add_comm f]
    have := falls b (pos b hb) (inr b hb) (line b) (line b + f) (boxL b hb) (infp b hb) (by linarith)
    rw [add_sub_cancel_left, μE, ← eL] at this
    have := (abs_le.mp (hS b hb)).2
    have := mul_pos μ0 w0
    linarith
  have down : ∀ b ∈ Icc u v, 0 < rateSum rows b (exp (-f) * lineK φ₀ φ₁ m b) := fun b hb => by
    rw [eL, ← exp_add, add_comm (-f), ← sub_eq_add_neg]
    have := falls b (pos b hb) (inr b hb) (line b - f) (line b) (infm b hb) (boxL b hb) (by linarith)
    rw [sub_sub_cancel, μE, ← eL] at this
    have := (abs_le.mp (hS b hb)).1
    have := mul_pos μ0 w0
    linarith
  have below : ∀ b ∈ Icc u v, (sumRows rows fun row => row.valueAt b (lineK φ₀ φ₁ m b)) ≤ highest rows b := fun b hb => by
    have p1 := down b hb
    have p2 := up b hb
    rw [eL, ← exp_add] at p1 p2
    rw [eL]
    exact CountingPeaksRidgeBest.under_highest h hs (pos b hb) (by linarith) p1 p2 (line b)
  exact ⟨f, f0, up, down, fun M hM => three_parts hA Λ0 E0 w0 w1 rfl wE1 (hW _ (line_least h u0 hm (fun b hb => (most b hb).2) below hM)) (hSp _ (by positivity) fun b hb => (abs_le.mp (hS b hb)).2)
      (hSm _ (by positivity) fun b hb => by linarith [(abs_le.mp (hS b hb)).1])⟩

end Surpyval.CountingPeaksRidge

#print axioms Surpyval.CountingPeaksRidge.ridge_ceiling
#print axioms Surpyval.CountingPeaksRidge.ridge_ceiling_near
