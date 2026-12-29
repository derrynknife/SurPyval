import SurpyvalProofs.CountingPeaksRidge
import SurpyvalProofs.SolvedGompertzRanges

/-!
# A ceiling on the ridge of a Gompertz

**Theorem 10** of `docs/proofs/counting_peaks.rst` as it stands for a Gompertz ("The other families"), with the hazard `k e ^ (b y)` on the age and a shape `b` of any sign, so for pieces that go over 0 too. `gRateSum` and `gLineSum rows φ₁` are the slopes `ℓ_φ` and `D`, and
`gHighest rows b` is `ℓ*(b)`. The proofs are those of `CountingPeaksRidge.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksRidgeGompertz

open SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksCeiling SolvedManyPeaksRanges SolvedManyPeaksRate SolvedManyPeaksStart SolvedGompertzPieces SolvedGompertzRate SolvedGompertzStrips SolvedGompertzRanges SolvedGompertzCurve

variable {rows : List Row}

/-- **Theorem 10** of counting_peaks.rst, for a Gompertz. `W` is at least `ℓ(m, φ₀) + D(ξ) (b - m)` for all `ξ` and `b` of the piece, each by itself, and `S⁺`, `S⁻` at least the slope in `φ` on the line and minus that. If for some `f > 0` the slope is below 0 at `φ(b) + f` all over the piece, then
`ℓ* ≤ W + max (S⁺ (e ^ f - 1)) (S⁻ κ)` there, with `κ = 1`, or `κ = 1 - e ^ (-f)` if the slope is above 0 at `φ(b) - f` all over it. -/
theorem gompertz_ridge_ceiling (h : ∀ row ∈ rows, row.Legal) {u v m φ₀ φ₁ W Sp Sm f κ : ℝ} (hm : m ∈ Icc u v)
    (hW : ∀ ξ ∈ Icc u v, ∀ b ∈ Icc u v, (sumRows rows fun row => row.gValue m (exp φ₀)) + gLineSum rows φ₁ ξ (lineK φ₀ φ₁ m ξ) * (b - m) ≤ W)
    (hSp : ∀ b ∈ Icc u v, gRateSum rows b (lineK φ₀ φ₁ m b) ≤ Sp) (hSm : ∀ b ∈ Icc u v, -gRateSum rows b (lineK φ₀ φ₁ m b) ≤ Sm) (hSp0 : 0 ≤ Sp) (hSm0 : 0 ≤ Sm) (hf : 0 < f)
    (up : ∀ b ∈ Icc u v, gRateSum rows b (exp f * lineK φ₀ φ₁ m b) < 0) (hκ : κ = 1 ∨ κ = 1 - exp (-f) ∧ ∀ b ∈ Icc u v, 0 < gRateSum rows b (exp (-f) * lineK φ₀ φ₁ m b)) :
    ∀ b ∈ Icc u v, gHighest rows b ≤ W + max (Sp * (exp f - 1)) (Sm * κ) := by
  intro b hb
  have k0 := lineK_pos φ₀ φ₁ m b
  set k := lineK φ₀ φ₁ m b with hk
  -- on the line
  have line : (sumRows rows fun row => row.gValue b k) ≤ W := by
    obtain ⟨ξ, hξ, e⟩ := mean_step (convex_Icc u v) (g := fun b => sumRows rows fun row => row.gValue b (lineK φ₀ φ₁ m b)) (g' := fun b => gLineSum rows φ₁ b (lineK φ₀ φ₁ m b))
      (fun x hx => hasDeriv_sumRows (F := fun row b => row.gValue b (lineK φ₀ φ₁ m b)) (F' := fun row b => row.gAlong φ₁ b (lineK φ₀ φ₁ m b)) fun row hr =>
        Row.hasDeriv_gValue (h row hr) (hasDeriv_lineK φ₀ φ₁ m x) (lineK_pos _ _ _ _)) hm hb
    have em : lineK φ₀ φ₁ m m = exp φ₀ := by simp [lineK]
    rw [em] at e
    have := hW ξ hξ b hb
    linarith
  -- in the rate
  have conc := gomp_conc h b k0
  have d : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.gValue b (x * k)) (gRateSum rows b (x * k) / x) x := fun x hx => by
    refine (hasDeriv_sumRows (F := fun row x => row.gValue b (x * k)) (F' := fun row x => row.gRate b (x * k) / x) fun row hr => (Row.hasDeriv_gRateIn (h row hr) k0 hx).1).congr_deriv ?_
    unfold gRateSum sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
  set g := fun x => sumRows rows fun row => row.gValue b (x * k) with hg
  have g1 : g 1 ≤ W := by simpa [hg] using line
  have t1 : ∀ y, 0 < y → g y ≤ g 1 + gRateSum rows b k * (y - 1) := fun y hy => by
    have := tangent_above conc one_pos hy (d 1 one_pos)
    rwa [one_mul, div_one] at this
  have far : ∀ y, 0 < y → g y ≤ W + max (Sp * (exp f - 1)) (Sm * κ) := fun y hy => by
    have ef : 1 < exp f := one_lt_exp_iff.mpr hf
    have rise : ∀ y, 1 ≤ y → y ≤ exp f → g y ≤ W + Sp * (exp f - 1) := fun y h1 h2 => by
      have a := t1 y (by linarith)
      have b1 : gRateSum rows b k * (y - 1) ≤ Sp * (y - 1) := mul_le_mul_of_nonneg_right (hSp b hb) (by linarith)
      have b2 : Sp * (y - 1) ≤ Sp * (exp f - 1) := mul_le_mul_of_nonneg_left (by linarith) hSp0
      linarith
    have low : ∀ y, 0 < y → y ≤ 1 → g y ≤ W + Sm * (1 - y) := fun y h0 h1 => by
      have a := t1 y h0
      have b1 : -gRateSum rows b k * (1 - y) ≤ Sm * (1 - y) := mul_le_mul_of_nonneg_right (hSm b hb) (by linarith)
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
          have b1 : gRateSum rows b (exp (-f) * k) / exp (-f) * (y - exp (-f)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (div_pos (down b hb) e0).le (by linarith)
          have := low _ e0 e1
          linarith
    · refine le_trans ?_ (add_le_add_right (le_max_left _ _) W)
      rcases le_total y (exp f) with h2 | h2
      · exact rise y h1 h2
      · have e0 := exp_pos f
        have a := tangent_above conc e0 hy (d _ e0)
        have b1 : gRateSum rows b (exp f * k) / exp f * (y - exp f) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (div_neg_of_neg_of_pos (up b hb) e0).le (by linarith)
        have := rise _ ef.le le_rfl
        linarith
  refine SolvedGompertzDown.gHighest_le fun k' hk' => ?_
  rw [gompLogLik_eq h b hk']
  have := far (k' / k) (div_pos hk' k0)
  simp only [hg] at this
  rwa [div_mul_cancel₀ _ k0.ne'] at this

/-- The least number `W` is above the highest value on the piece by the order `w ^ 2`: `B` bounds the slope of `D` along the line. -/
lemma line_least (h : ∀ row ∈ rows, row.Legal) {u v m φ₀ φ₁ B M : ℝ} (hm : m ∈ Icc u v) (hB : ∀ b ∈ Icc u v, |sumRows rows fun row => row.gBends φ₁ b (lineK φ₀ φ₁ m b)| ≤ B) (below : ∀ b ∈ Icc u v, (sumRows rows fun row => row.gValue b (lineK φ₀ φ₁ m b)) ≤ gHighest rows b) (hM : ∀ b ∈ Icc u v, gHighest rows b ≤ M) :
    ∀ ξ ∈ Icc u v, ∀ b ∈ Icc u v, (sumRows rows fun row => row.gValue m (exp φ₀)) + gLineSum rows φ₁ ξ (lineK φ₀ φ₁ m ξ) * (b - m) ≤ M + B * (v - u) ^ 2 := by
  intro ξ hξ b hb
  have w0 : 0 ≤ v - u := by linarith [hb.1, hb.2]
  have B0 : 0 ≤ B := (abs_nonneg _).trans (hB m hm)
  have dist : ∀ b ∈ Icc u v, ∀ b' ∈ Icc u v, |b - b'| ≤ v - u := fun b hb b' hb' => abs_le.mpr ⟨by linarith [hb.1, hb'.2], by linarith [hb.2, hb'.1]⟩
  have hd : ∀ x ∈ Icc u v, HasDerivAt (fun b => sumRows rows fun row => row.gValue b (lineK φ₀ φ₁ m b)) (gLineSum rows φ₁ x (lineK φ₀ φ₁ m x)) x := fun x hx =>
    hasDeriv_sumRows (F := fun row b => row.gValue b (lineK φ₀ φ₁ m b)) (F' := fun row b => row.gAlong φ₁ b (lineK φ₀ φ₁ m b)) fun row hr => Row.hasDeriv_gValue (h row hr) (hasDeriv_lineK φ₀ φ₁ m x) (lineK_pos _ _ _ _)
  obtain ⟨ζ, hζ, e⟩ := mean_step (convex_Icc u v) hd hm hb
  have em : lineK φ₀ φ₁ m m = exp φ₀ := by simp [lineK]
  rw [em] at e
  have gb := (below b hb).trans (hM b hb)
  have mv := moves_by (g := fun b => gLineSum rows φ₁ b (lineK φ₀ φ₁ m b)) (g' := fun b => sumRows rows fun row => row.gBends φ₁ b (lineK φ₀ φ₁ m b))
    (fun x hx => hasDeriv_sumRows (F := fun row b => row.gAlong φ₁ b (lineK φ₀ φ₁ m b)) (F' := fun row b => row.gBends φ₁ b (lineK φ₀ φ₁ m b)) fun row hr => Row.hasDeriv_gAlong (h row hr) (hasDeriv_lineK φ₀ φ₁ m x) (lineK_pos _ _ _ _)) hB hζ hξ
  have mv2 := mv.trans (mul_le_mul_of_nonneg_left (dist ξ hξ ζ hζ) B0)
  have mv3 : (gLineSum rows φ₁ ξ (lineK φ₀ φ₁ m ξ) - gLineSum rows φ₁ ζ (lineK φ₀ φ₁ m ζ)) * (b - m) ≤ B * (v - u) * (v - u) := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul]; exact mul_le_mul mv2 (dist b hb m hm) (abs_nonneg _) (by positivity)
  have e2 : B * (v - u) * (v - u) = B * (v - u) ^ 2 := by ring
  linarith

/-- **Theorem 10** of counting_peaks.rst, its last claim, for a Gompertz. `a` is a shape with a best rate above 0, some row says something, `Φ` is a bound for the slopes of the lines and `A` the constant by which the bounds may be off. Then there is a constant `C` such that for every short enough piece near `a`, of the length `h`, every `m`
in it with the best `φ₀` there and every line through it: if `W` and `S±` are off by at most `A h ^ 2` from the least that Theorem 10 allows, there is an `f` with both conditions, and `U` is above the highest value of `ℓ*` on the piece by at most `C h ^ 2`. -/
theorem gompertz_ridge_ceiling_near (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) {a c₀ : ℝ} (h0 : gRateSum rows a (exp c₀) = 0) {Φ A : ℝ} (hΦ : 0 ≤ Φ) (hA : 0 ≤ A) :
    ∃ δ > 0, ∃ C ≥ 0, ∀ u v m φ₀ φ₁ W Sp Sm, a - δ < u → u < v → v < a + δ → m ∈ Icc u v → |φ₁| ≤ Φ → gRateSum rows m (exp φ₀) = 0 →
      (∀ W', (∀ ξ ∈ Icc u v, ∀ b ∈ Icc u v, (sumRows rows fun row => row.gValue m (exp φ₀)) + gLineSum rows φ₁ ξ (lineK φ₀ φ₁ m ξ) * (b - m) ≤ W') → W ≤ W' + A * (v - u) ^ 2) →
      (∀ s, 0 ≤ s → (∀ b ∈ Icc u v, gRateSum rows b (lineK φ₀ φ₁ m b) ≤ s) → Sp ≤ s + A * (v - u) ^ 2) → (∀ s, 0 ≤ s → (∀ b ∈ Icc u v, -gRateSum rows b (lineK φ₀ φ₁ m b) ≤ s) → Sm ≤ s + A * (v - u) ^ 2) →
      ∃ f > 0, (∀ b ∈ Icc u v, gRateSum rows b (exp f * lineK φ₀ φ₁ m b) < 0) ∧ (∀ b ∈ Icc u v, 0 < gRateSum rows b (exp (-f) * lineK φ₀ φ₁ m b)) ∧
        ∀ M, (∀ b ∈ Icc u v, gHighest rows b ≤ M) → W + max (Sp * (exp f - 1)) (Sm * (1 - exp (-f))) ≤ M + C * (v - u) ^ 2 := by
  -- the numbers near the point
  set μ := gBendSum rows a (exp c₀) / 2 with hμd
  have μ0 : 0 < μ := half_pos (CountingPeaksRidgeBest.g_best_bends h hs a (exp_pos _) h0)
  set T := |sumRows rows fun row => row.gRateMoves 0 a (exp c₀)| + |sumRows rows fun row => row.gBends 0 a (exp c₀)| + |sumRows rows fun row => row.gRateTwice a (exp c₀)| + 1 with hT
  have tw : (sumRows rows fun row => row.gRateTwice a (exp c₀)) = -(2 * μ) := by rw [g_twice_sum h (exp_pos _), h0, hμd]; ring
  have T0 : 0 < T := by positivity
  have n1 := (g_near_moves (b := a) (c := c₀) h 0).abs.eventually (gt_mem_nhds (show |sumRows rows fun row => row.gRateMoves 0 a (exp c₀)| < T by rw [hT]; linarith [abs_nonneg (sumRows rows fun row => row.gBends 0 a (exp c₀)), abs_nonneg (sumRows rows fun row => row.gRateTwice a (exp c₀))]))
  have n2 := (g_near_bends (b := a) (c := c₀) h 0).abs.eventually (gt_mem_nhds (show |sumRows rows fun row => row.gBends 0 a (exp c₀)| < T by rw [hT]; linarith [abs_nonneg (sumRows rows fun row => row.gRateMoves 0 a (exp c₀)), abs_nonneg (sumRows rows fun row => row.gRateTwice a (exp c₀))]))
  have n3 := (g_near_twice (b := a) (c := c₀) h).abs.eventually (gt_mem_nhds (show |sumRows rows fun row => row.gRateTwice a (exp c₀)| < T by rw [hT]; linarith [abs_nonneg (sumRows rows fun row => row.gRateMoves 0 a (exp c₀)), abs_nonneg (sumRows rows fun row => row.gBends 0 a (exp c₀))]))
  have n4 := (g_near_twice (b := a) (c := c₀) h).eventually (gt_mem_nhds (show (sumRows rows fun row => row.gRateTwice a (exp c₀)) < -μ by rw [tw]; linarith))
  obtain ⟨r, hr, box'⟩ := box (P := fun b c => |sumRows rows fun row => row.gRateMoves 0 b (exp c)| < T ∧ |sumRows rows fun row => row.gBends 0 b (exp c)| < T ∧ |sumRows rows fun row => row.gRateTwice b (exp c)| < T ∧ (sumRows rows fun row => row.gRateTwice b (exp c)) < -μ)
    (n1.and (n2.and (n3.and n4)))
  -- the slope in the log of the rate falls
  have falls : ∀ b, |b - a| < r → ∀ c c', |c - c₀| < r → |c' - c₀| < r → c ≤ c' → gRateSum rows b (exp c') ≤ gRateSum rows b (exp c) - μ * (c' - c) := fun b hb c c' hc hc' hcc => by
    have hd : ∀ x ∈ Icc c c', HasDerivAt (fun x => gRateSum rows b (exp x)) (sumRows rows fun row => row.gRateTwice b (exp x)) x := fun x _ =>
      hasDeriv_sumRows (F := fun row x => row.gRate b (exp x)) (F' := fun row x => row.gRateTwice b (exp x)) fun row hr => g_rate_log (h row hr) (exp_pos x) rfl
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
  have s1 : gRateSum rows a (exp (c₀ + ρ)) < 0 := by
    have := falls a self c₀ (c₀ + ρ) at_c at_p (by linarith)
    rw [h0] at this; nlinarith
  have s2 : 0 < gRateSum rows a (exp (c₀ - ρ)) := by
    have := falls a self (c₀ - ρ) c₀ at_m at_c (by linarith)
    rw [h0] at this; nlinarith
  have cS : ∀ c, ContinuousAt (fun b => gRateSum rows b (exp c)) a := fun c => ContinuousAt.comp (f := fun b : ℝ => (b, c)) (x := a) (g_near_rate (c := c) h) (by fun_prop)
  obtain ⟨δ₁, hδ₁, near⟩ := Metric.eventually_nhds_iff.mp (((cS (c₀ + ρ)).eventually (gt_mem_nhds s1)).and ((cS (c₀ - ρ)).eventually (lt_mem_nhds s2)))
  set Λ := T * (1 + Φ) with hΛ
  have Λ0 : 0 < Λ := by positivity
  set E := Λ / μ + 1 with hE
  have E0 : 0 < E := by positivity
  set δ := min (min δ₁ 1) (min (r / 2) (min (1 / 2) (min (r / (8 * (Φ + 1))) (min (r / (8 * E)) (1 / (2 * E)))))) with hδ
  refine ⟨δ, by positivity, T * (1 + Φ) ^ 2 + A + 2 * (Λ + A) * E, by positivity, fun u v m φ₀ φ₁ W Sp Sm hu huv hv hm hφ₁ hbest hW hSp hSm => ?_⟩
  have d1 : δ ≤ δ₁ := (min_le_left _ _).trans (min_le_left _ _)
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
  have inb : ∀ b ∈ Icc u v, |b - a| < δ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have inr : ∀ b ∈ Icc u v, |b - a| < r := fun b hb => (inb b hb).trans_le (by linarith)
  have dist : ∀ b ∈ Icc u v, ∀ b' ∈ Icc u v, |b - b'| ≤ w := fun b hb b' hb' => abs_le.mpr ⟨by rw [hw]; linarith [hb.1, hb'.2], by rw [hw]; linarith [hb.2, hb'.1]⟩
  have best := CountingPeaksRidgeBest.g_signs h (CountingPeaksRidgeBest.g_early_at_best h hs (exp_pos _) h0) hbest
  have φ₀in : |φ₀ - c₀| ≤ ρ := by
    obtain ⟨g1, g2⟩ := near (y := m) (by rw [Real.dist_eq]; exact (inb m hm).trans_le d1)
    refine abs_le.mpr ⟨?_, ?_⟩
    · by_contra hc
      exact absurd (best.2 _ (show φ₀ < c₀ - ρ by linarith [not_le.mp hc])) (not_lt.mpr g2.le)
    · by_contra hc
      exact absurd (best.1 _ (show c₀ + ρ < φ₀ by linarith [not_le.mp hc])) (not_lt.mpr g1.le)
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
  have turnM : ∀ b k, (sumRows rows fun row => row.gRateMoves φ₁ b k) = (sumRows rows fun row => row.gRateMoves 0 b k) + φ₁ * sumRows rows fun row => row.gRateTwice b k := fun b k => by
    rw [← sumRows_scaled, ← sumRows_add]; exact sumRows_congr fun row _ => by rw [← g_turn_moves, zero_add]
  have turnB : ∀ b k, (sumRows rows fun row => row.gBends φ₁ b k) = (sumRows rows fun row => row.gBends 0 b k) + 2 * φ₁ * (sumRows rows fun row => row.gRateMoves 0 b k) + φ₁ ^ 2 * sumRows rows fun row => row.gRateTwice b k := fun b k => by
    rw [← sumRows_scaled, ← sumRows_scaled, ← sumRows_add, ← sumRows_add]; exact sumRows_congr fun row _ => by rw [← g_turn_bends, zero_add]
  have most : ∀ b ∈ Icc u v, |sumRows rows fun row => row.gRateMoves φ₁ b (lineK φ₀ φ₁ m b)| ≤ Λ ∧ |sumRows rows fun row => row.gBends φ₁ b (lineK φ₀ φ₁ m b)| ≤ T * (1 + Φ) ^ 2 := fun b hb => by
    obtain ⟨g1, g2, g3, -⟩ := box' b (line b) (inr b hb) (boxL b hb)
    rw [eL, turnM, turnB]
    have p1 : |φ₁ * sumRows rows fun row => row.gRateTwice b (exp (line b))| ≤ Φ * T := by rw [abs_mul]; exact mul_le_mul hφ₁ g3.le (abs_nonneg _) hΦ
    have p2 : |2 * φ₁ * sumRows rows fun row => row.gRateMoves 0 b (exp (line b))| ≤ 2 * Φ * T := by
      rw [abs_mul, abs_mul, abs_two]; exact mul_le_mul (by linarith) g1.le (abs_nonneg _) (by positivity)
    have p3 : |φ₁ ^ 2 * sumRows rows fun row => row.gRateTwice b (exp (line b))| ≤ Φ ^ 2 * T := by
      rw [abs_mul, abs_pow]; exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg _) hφ₁ 2) g3.le (abs_nonneg _) (by positivity)
    constructor
    · refine (abs_add_le _ _).trans ?_
      rw [hΛ]; linarith
    · refine (abs_add_le _ _).trans ((add_le_add (abs_add_le _ _) le_rfl).trans ?_)
      have : T * (1 + Φ) ^ 2 = T + 2 * Φ * T + Φ ^ 2 * T := by ring
      rw [this]; linarith
  -- the slope in the rate on the line
  have hS : ∀ b ∈ Icc u v, |gRateSum rows b (lineK φ₀ φ₁ m b)| ≤ Λ * w := fun b hb => by
    have := moves_by (g := fun b => gRateSum rows b (lineK φ₀ φ₁ m b)) (g' := fun b => sumRows rows fun row => row.gRateMoves φ₁ b (lineK φ₀ φ₁ m b))
      (fun x hx => hasDeriv_sumRows (F := fun row b => row.gRate b (lineK φ₀ φ₁ m b)) (F' := fun row b => row.gRateMoves φ₁ b (lineK φ₀ φ₁ m b)) fun row hr => Row.hasDeriv_gRate (h row hr) (hasDeriv_lineK φ₀ φ₁ m x) (lineK_pos _ _ _ _))
      (fun x hx => (most x hx).1) hm hb
    have em : lineK φ₀ φ₁ m m = exp φ₀ := by simp [lineK]
    simp only [em, hbest, sub_zero] at this
    exact this.trans (mul_le_mul_of_nonneg_left (dist b hb m hm) Λ0.le)
  set f := E * w with hf
  have f0 : 0 < f := by positivity
  have μE : μ * f = Λ * w + μ * w := by rw [hf, hE]; field_simp
  have infp : ∀ b ∈ Icc u v, |line b + f - c₀| < r := fun b hb => by have := abs_le.mp (linein b hb); exact abs_lt.mpr ⟨by linarith, by linarith⟩
  have infm : ∀ b ∈ Icc u v, |line b - f - c₀| < r := fun b hb => by have := abs_le.mp (linein b hb); exact abs_lt.mpr ⟨by linarith, by linarith⟩
  have up : ∀ b ∈ Icc u v, gRateSum rows b (exp f * lineK φ₀ φ₁ m b) < 0 := fun b hb => by
    rw [eL, ← exp_add, add_comm f]
    have := falls b (inr b hb) (line b) (line b + f) (boxL b hb) (infp b hb) (by linarith)
    rw [add_sub_cancel_left, μE, ← eL] at this
    have := (abs_le.mp (hS b hb)).2
    have := mul_pos μ0 w0
    linarith
  have down : ∀ b ∈ Icc u v, 0 < gRateSum rows b (exp (-f) * lineK φ₀ φ₁ m b) := fun b hb => by
    rw [eL, ← exp_add, add_comm (-f), ← sub_eq_add_neg]
    have := falls b (inr b hb) (line b - f) (line b) (infm b hb) (boxL b hb) (by linarith)
    rw [sub_sub_cancel, μE, ← eL] at this
    have := (abs_le.mp (hS b hb)).1
    have := mul_pos μ0 w0
    linarith
  have below : ∀ b ∈ Icc u v, (sumRows rows fun row => row.gValue b (lineK φ₀ φ₁ m b)) ≤ gHighest rows b := fun b hb => by
    have p1 := down b hb
    have p2 := up b hb
    rw [eL, ← exp_add] at p1 p2
    rw [eL]
    exact CountingPeaksRidgeBest.g_under_highest h (by linarith) p1 p2 (line b)
  exact ⟨f, f0, up, down, fun M hM => CountingPeaksRidge.three_parts hA Λ0 E0 w0 w1 rfl wE1 (hW _ (line_least h hm (fun b hb => (most b hb).2) below hM)) (hSp _ (by positivity) fun b hb => (abs_le.mp (hS b hb)).2)
      (hSm _ (by positivity) fun b hb => by linarith [(abs_le.mp (hS b hb)).1])⟩

end Surpyval.CountingPeaksRidgeGompertz

#print axioms Surpyval.CountingPeaksRidgeGompertz.gompertz_ridge_ceiling
#print axioms Surpyval.CountingPeaksRidgeGompertz.gompertz_ridge_ceiling_near
