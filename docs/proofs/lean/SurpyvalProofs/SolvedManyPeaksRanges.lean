import SurpyvalProofs.SolvedManyPeaksCeiling
import SurpyvalProofs.StripKinds

/-!
# The ranges on a short stretch, and what kind it is of

For Theorems 3 (b) and 4 of `docs/proofs/solved_many_peaks.rst`: near a shape at which the best rate is above 0 the ranges that Theorem 18 (a), (b) of the
counting page asks for (`StripData`) are as narrow as one likes on every stretch that is short enough (`ranges_shrink`), for a line on which the best rate
moves with the shape to the first order (`tangent_line`). So, near such a shape,

* `second_near`: if the slope of `ℓ*` is not 0 there, every short stretch is of the second kind;
* `third_near`: if it is 0, and the second slope is not, every short stretch with no such shape at its ends is of the third kind;
* `end_kind`: at one shape `EndKind` says just that the slope is not 0.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksRanges

open SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksCeiling

variable {rows : List Row}

/-! ## Continuity in the shape and the rate at once -/

section Joint

variable {b c : ℝ} (hb : 0 < b)
include hb

lemma near_power {p : ℝ} (hp : 0 ≤ p) : ContinuousAt (fun b : ℝ => p ^ b) b := (hasDeriv_power hp hb).continuousAt

lemma near_var {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : ContinuousAt (fun x : ℝ × ℝ => ageVar p q x.1) (b, c) := by
  have h1 : ContinuousAt (fun b => ageVar p q b) b := by
    unfold ageVar
    have hq := near_power hb (hp.trans hpq.le)
    have hp' := near_power hb hp
    refine (continuousAt_const.div (continuousAt_id.pow 2) (pow_ne_zero 2 hb.ne')).sub (((hq.mul hp').mul continuousAt_const).div ((hq.sub hp').pow 2) ?_)
    exact pow_ne_zero 2 (power_gap hp hpq hb).ne'
  exact ContinuousAt.comp (f := Prod.fst) (x := (b, c)) h1 continuousAt_fst

lemma near_moves (h : ∀ row ∈ rows, row.Legal) (φ : ℝ) : ContinuousAt (fun x : ℝ × ℝ => sumRows rows fun row => row.inRateMoves φ x.1 (exp x.2)) (b, c) := by
  refine near_sum fun row hr => ?_
  obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  unfold Row.inRateMoves
  have zs : ContinuousAt (fun x : ℝ × ℝ => exp x.2 * hazSize row.l row.aliveAt x.1 * (φ + ageMean row.l row.aliveAt x.1)) (b, c) := by
    rcases hls.eq_or_lt with e | lt
    · have : (fun x : ℝ × ℝ => exp x.2 * hazSize row.l row.aliveAt x.1 * (φ + ageMean row.l row.aliveAt x.1)) = fun _ => 0 := by funext x; rw [e]; simp [hazSize]
      rw [this]; exact continuousAt_const
    · exact (near_haz hb hl hls).mul (continuousAt_const.add (near_mean hb hl lt))
  have part : ∀ p q : ℝ, 0 ≤ p → p < q → ContinuousAt (fun x : ℝ × ℝ => etaOf (exp x.2 * hazSize p q x.1) * (1 - exp x.2 * hazSize p q x.1 - etaOf (exp x.2 * hazSize p q x.1)) *
      (φ + ageMean p q x.1)) (b, c) := fun p q hp hpq =>
    ((near_eta hb hp hpq).mul ((continuousAt_const.sub (near_haz hb hp hpq.le)).sub (near_eta hb hp hpq))).mul (continuousAt_const.add (near_mean hb hp hpq))
  exact continuousAt_const.mul ((zs.neg.add (near_onEnd fun q hq => part _ _ (hl.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (near_onEnd fun r hr => part _ _ hl (WithTop.coe_lt_coe.mp (hr ▸ hlr))))

lemma near_bends (h : ∀ row ∈ rows, row.Legal) (φ : ℝ) : ContinuousAt (fun x : ℝ × ℝ => sumRows rows fun row => row.bendsAlong φ x.1 (exp x.2)) (b, c) := by
  refine near_sum fun row hr => ?_
  obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  unfold Row.bendsAlong bendPart
  have zs : ContinuousAt (fun x : ℝ × ℝ => exp x.2 * hazSize row.l row.aliveAt x.1 * ((φ + ageMean row.l row.aliveAt x.1) ^ 2 + ageVar row.l row.aliveAt x.1)) (b, c) := by
    rcases hls.eq_or_lt with e | lt
    · have : (fun x : ℝ × ℝ => exp x.2 * hazSize row.l row.aliveAt x.1 * ((φ + ageMean row.l row.aliveAt x.1) ^ 2 + ageVar row.l row.aliveAt x.1)) = fun _ => 0 := by
        funext x; rw [e]; simp [hazSize]
      rw [this]; exact continuousAt_const
    · exact (near_haz hb hl hls).mul (((continuousAt_const.add (near_mean hb hl lt)).pow 2).add (near_var hb hl lt))
  have part : ∀ p q : ℝ, 0 ≤ p → p < q → ContinuousAt (fun x : ℝ × ℝ => etaOf (exp x.2 * hazSize p q x.1) * ageVar p q x.1 +
      etaOf (exp x.2 * hazSize p q x.1) * (1 - exp x.2 * hazSize p q x.1 - etaOf (exp x.2 * hazSize p q x.1)) * (φ + ageMean p q x.1) ^ 2) (b, c) := fun p q hp hpq =>
    ((near_eta hb hp hpq).mul (near_var hb hp hpq)).add
      (((near_eta hb hp hpq).mul ((continuousAt_const.sub (near_haz hb hp hpq.le)).sub (near_eta hb hp hpq))).mul ((continuousAt_const.add (near_mean hb hp hpq)).pow 2))
  exact continuousAt_const.mul ((zs.neg.add (near_onEnd fun q hq => part _ _ (hl.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (near_onEnd fun r hr => part _ _ hl (WithTop.coe_lt_coe.mp (hr ▸ hlr))))

lemma near_rate (h : ∀ row ∈ rows, row.Legal) : ContinuousAt (fun x : ℝ × ℝ => rateSum rows x.1 (exp x.2)) (b, c) := by
  refine ((near_line hb h 1).sub (near_line hb h 0)).congr (Eventually.of_forall fun x => ?_)
  have := turn_sum (rows := rows) 0 1 x.1 (exp x.2)
  simp only [zero_add, one_mul] at this
  simp only [Pi.sub_apply, this]; ring

lemma twice_sum (h : ∀ row ∈ rows, row.Legal) {k : ℝ} (hk : 0 < k) : (sumRows rows fun row => row.rateTwice b k) = rateSum rows b k - bendSum rows b k := by
  unfold rateSum bendSum; rw [← sumRows_sub]; exact sumRows_congr fun row hr => rateTwice_eq (h row hr) hb hk

lemma near_bendSum (h : ∀ row ∈ rows, row.Legal) : ContinuousAt (fun x : ℝ × ℝ => bendSum rows x.1 (exp x.2)) (b, c) := by
  refine ((near_rate hb h).sub (near_twice hb h)).congr ?_
  have : ∀ᶠ x : ℝ × ℝ in 𝓝 (b, c), 0 < x.1 := continuousAt_fst.eventually (lt_mem_nhds hb)
  filter_upwards [this] with x hx
  simp only [Pi.sub_apply]
  rw [twice_sum hx h (exp_pos _)]; ring

end Joint

/-! ## What (D) gives -/

lemma late_says {row : Row} {s : ℝ} (h : Row.LateAt s row) : row.Says := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨h₁, h₂⟩ := h
  cases seen with
  | failedAt x => trivial
  | running x => simp only [Row.start] at h₁; subst h₁; exact h₂
  | failedBy x => simp only [Row.start] at h₁; subst h₁; exact absurd h₂ (lt_irrefl _)
  | failedBetween a b => simp only [Row.start] at h₁; subst h₁; exact Or.inl h₂

lemma apart_says (hD : Apart rows) : ∃ row ∈ rows, row.Says := by
  obtain ⟨s, e, ⟨row, hr, hs⟩, -⟩ := hD
  exact ⟨row, hr, late_says hs⟩

/-- One row that ends before its window does is enough for the likelihood to bend down in the rate. -/
lemma bendSum_pos_early (h : ∀ row ∈ rows, row.Legal) (hE : ∃ row ∈ rows, ∃ e, Row.EarlyAt e row) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : 0 < bendSum rows b k := by
  have share : ∀ (F : Row → ℝ) (c : ℝ), (sumRows rows fun row => F row / c) = sumRows rows F / c := fun F c => by
    unfold sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
  have d₁ : HasDerivAt (fun x => rateSum rows b (x * k) / x) (-bendSum rows b k) 1 := by
    have t := hasDeriv_sumRows (F := fun row x => row.inRate b (x * k) / x) (F' := fun row x => -(row.bendsInRate b (x * k) / x ^ 2)) (b := 1)
      fun row hr => (Row.hasDeriv_rate (h row hr) hb hk one_pos).2
    rw [sumRows_neg, share] at t
    simp only [one_mul, one_pow, div_one] at t
    exact t.congr_of_eventuallyEq (Eventually.of_forall fun y => (share _ _).symm)
  have d₂ : HasDerivAt (fun x => rateSum rows b (x * k) / x) (k * (inRate (inRate (inTwo rows)) (b, k) * k)) 1 := by
    have t := (inTwo_deriv h (mem_domain (rows := rows) hb hk)).2
    have t' := (HasDerivAt.comp (1:ℝ) (h₂ := fun k => inRate (inTwo rows) (b, k)) (h := fun x : ℝ => x * k) (by simpa using t) ((hasDerivAt_id (1:ℝ)).mul_const k)).const_mul k
    simp only [one_mul] at t'
    refine t'.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds one_pos] with x hx
    have := inRate_rows h hb (mul_pos hx hk)
    simp only [Function.comp]
    rw [div_eq_iff hx.ne', show rateSum rows b (x * k) = _ from this.symm]; ring
  have e := d₁.unique d₂
  have := bends_down_early h hE hb hk.le (mem_domain hb hk)
  nlinarith [mul_pos hk hk]

/-- With (D) the likelihood bends down in the rate, at every rate above 0. -/
lemma bendSum_pos (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : 0 < bendSum rows b k := by
  obtain ⟨-, e, -, ⟨row, hr, he⟩, -⟩ := hD
  exact bendSum_pos_early h ⟨row, hr, e, he⟩ hb hk

/-! ## The ranges -/

/-- The line on which the slope along it does not move with the rate: it touches the curve of the best rates. -/
lemma tangent_line (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) (h0 : rateSum rows b k = 0) (ψ : ℝ) :
    ∃ φ, (sumRows rows fun row => row.inRateMoves φ b k) = 0 ∧ (sumRows rows fun row => row.bendsAlong φ b k) = curveBend rows ψ b k := by
  have hB := bendSum_pos h hD hb hk
  have tw := twice_sum hb h hk
  rw [h0, zero_sub] at tw
  set M := sumRows rows fun row => row.inRateMoves ψ b k with hM
  refine ⟨ψ + M / bendSum rows b k, ?_, ?_⟩
  · have : (sumRows rows fun row => row.inRateMoves (ψ + M / bendSum rows b k) b k) = M + M / bendSum rows b k * sumRows rows fun row => row.rateTwice b k := by
      rw [hM, ← sumRows_scaled, ← sumRows_add]; exact sumRows_congr fun row _ => turn_moves _ _
    rw [this, tw]; field_simp; ring
  · have : (sumRows rows fun row => row.bendsAlong (ψ + M / bendSum rows b k) b k) = (sumRows rows fun row => row.bendsAlong ψ b k) + 2 * (M / bendSum rows b k) * M +
        (M / bendSum rows b k) ^ 2 * sumRows rows fun row => row.rateTwice b k := by
      rw [hM, ← sumRows_scaled, ← sumRows_scaled, ← sumRows_add, ← sumRows_add]; exact sumRows_congr fun row _ => turn_bends _ _
    rw [this, tw]; unfold curveBend; rw [← hM]; field_simp; ring

lemma box {P : ℝ → ℝ → Prop} {a c₀ : ℝ} (h : ∀ᶠ x : ℝ × ℝ in 𝓝 (a, c₀), P x.1 x.2) : ∃ r > 0, ∀ b c, |b - a| < r → |c - c₀| < r → P b c := by
  obtain ⟨r, hr, hall⟩ := Metric.eventually_nhds_iff.mp h
  exact ⟨r, hr, fun b c hb hc => hall (y := (b, c)) (by rw [Prod.dist_eq]; exact max_lt (by rwa [Real.dist_eq]) (by rwa [Real.dist_eq]))⟩

lemma log_near {x f : ℝ} (hx : |x - 1| ≤ f) (hf : f ≤ 1 / 2) : 0 < x ∧ |log x| ≤ 2 * f := by
  obtain ⟨h₁, h₂⟩ := abs_le.mp hx
  have x0 : 0 < x := by linarith
  refine ⟨x0, abs_le.mpr ⟨?_, by linarith [log_le_sub_one_of_pos x0]⟩⟩
  have := one_sub_inv_le_log_of_pos x0
  have : x⁻¹ ≤ 1 + 2 * f := by
    rw [inv_eq_one_div, div_le_iff₀ x0]
    nlinarith [(abs_nonneg _).trans hx]
  linarith

/-- **The ranges of Theorem 18 (a), (b) of the counting page shrink to a point** with the stretch, about a shape `a` at which the best rate `e ^ c₀` is above 0,
on any line through it: for every `w > 0` they are within `w` of the values at `a`, and `δ = s / μ` is at most `w`, on every stretch near enough to `a`, with any
shape `m` of it for the middle. `μ` and `f` do not depend on `w`. -/
theorem ranges_shrink (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a c₀ : ℝ} (ha : 0 < a) (h0 : rateSum rows a (exp c₀) = 0) (φ : ℝ) :
    ∃ μ > 0, ∃ f, ∀ w > 0, ∃ δ > 0, ∀ u v m, m ∈ Icc u v → a - δ < u → v < a + δ → ∃ c s, 0 ≤ s ∧ s / μ ≤ w ∧ |lineSum rows φ m (exp c) - lineSum rows φ a (exp c₀)| ≤ w ∧
      StripData rows φ u v m c s μ f ((sumRows rows fun row => row.bendsAlong φ a (exp c₀)) - w) ((sumRows rows fun row => row.bendsAlong φ a (exp c₀)) + w)
        ((sumRows rows fun row => row.inRateMoves φ a (exp c₀)) - w) ((sumRows rows fun row => row.inRateMoves φ a (exp c₀)) + w) := by
  have hB := bendSum_pos h hD ha (exp_pos c₀)
  set B := bendSum rows a (exp c₀) with hBdef
  -- the bend is bounded from below near `(a, c₀)`
  obtain ⟨r₀, hr₀, low⟩ := box (P := fun b c => B / 2 < bendSum rows b (exp c)) ((near_bendSum ha h (c := c₀)).eventually (lt_mem_nhds (by linarith)))
  set f := min (1 / 2) (r₀ / 8) with hf
  have hf0 : 0 < f := lt_min (by norm_num) (by linarith)
  have hf₁ : f ≤ 1 / 2 := min_le_left _ _
  have hf₂ : f ≤ r₀ / 8 := min_le_right _ _
  refine ⟨B / 8, by linarith, f, fun w hw => ?_⟩
  set Q := sumRows rows fun row => row.bendsAlong φ a (exp c₀)
  set M := sumRows rows fun row => row.inRateMoves φ a (exp c₀)
  set D := lineSum rows φ a (exp c₀)
  have close : ∀ {F : ℝ × ℝ → ℝ} (_ : ContinuousAt F (a, c₀)) {t : ℝ} (_ : 0 < t), ∀ᶠ x in 𝓝 (a, c₀), |F x - F (a, c₀)| < t := fun hF t ht => by
    simpa [Real.dist_eq] using Metric.tendsto_nhds.mp hF t ht
  obtain ⟨r₁, hr₁, near⟩ := box (P := fun b c => |(sumRows rows fun row => row.bendsAlong φ b (exp c)) - Q| < w ∧ |(sumRows rows fun row => row.inRateMoves φ b (exp c)) - M| < w ∧
    |lineSum rows φ b (exp c) - D| < w) ((close (near_bends ha h φ) hw).and ((close (near_moves ha h φ) hw).and (close (near_line ha h φ) hw)))
  -- how near the line comes to the best rates
  set d := min (min f w) (r₁ / 8) with hd
  have hd0 : 0 < d := lt_min (lt_min hf0 hw) (by linarith)
  have d₁ : d ≤ f := (min_le_left _ _).trans (min_le_left _ _)
  have d₂ : d ≤ w := (min_le_left _ _).trans (min_le_right _ _)
  have d₃ : d ≤ r₁ / 8 := min_le_right _ _
  obtain ⟨r₂, hr₂, small⟩ := box (P := fun b c => |rateSum rows b (exp c)| < B / 8 * d) (by
    have := close (near_rate ha h (c := c₀)) (t := B / 8 * d) (by positivity)
    simpa only [h0, sub_zero] using this)
  set r := min r₀ (min r₁ r₂) with hr
  have hr' : 0 < r := lt_min hr₀ (lt_min hr₁ hr₂)
  have l₀ : r ≤ r₀ := min_le_left _ _
  have l₁ : r ≤ r₁ := (min_le_right _ _).trans (min_le_left _ _)
  have l₂ : r ≤ r₂ := (min_le_right _ _).trans (min_le_right _ _)
  have hφ : 0 < 2 * (|φ| + 1) := by positivity
  refine ⟨min a (min r (r / (2 * (|φ| + 1)))), lt_min ha (lt_min hr' (div_pos hr' hφ)), fun u v m hm hu hv => ?_⟩
  set δ := min a (min r (r / (2 * (|φ| + 1)))) with hδ
  have e₀ : δ ≤ a := min_le_left _ _
  have e₁ : δ ≤ r := (min_le_right _ _).trans (min_le_left _ _)
  have e₂ : δ ≤ r / (2 * (|φ| + 1)) := (min_le_right _ _).trans (min_le_right _ _)
  have inside : ∀ b ∈ Icc u v, |b - a| < δ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have line : ∀ b, lineK (c₀ + φ * (m - a)) φ m b = exp (c₀ + φ * (b - a)) := fun b => by unfold lineK; congr 1; ring
  have off : ∀ b ∈ Icc u v, |φ * (b - a)| < r / 2 := fun b hb => by
    rw [abs_mul]
    have h₁ := (inside b hb).trans_le e₂
    rw [lt_div_iff₀ hφ] at h₁
    nlinarith [abs_nonneg φ, abs_nonneg (b - a), hr']
  have at_x : ∀ b ∈ Icc u v, ∀ x, 0 < x → x * lineK (c₀ + φ * (m - a)) φ m b = exp (c₀ + φ * (b - a) + log x) := fun b _ x hx => by
    rw [line, exp_add _ (log x), exp_log hx]; ring
  have dist_x : ∀ b ∈ Icc u v, ∀ x t R, |x - 1| ≤ t → t ≤ 1 / 2 → 4 * t ≤ R → r ≤ R → 0 < x ∧ |c₀ + φ * (b - a) + log x - c₀| < R := fun b hb x t R hx ht htR hR => by
    obtain ⟨x0, hl⟩ := log_near hx ht
    refine ⟨x0, ?_⟩
    have := off b hb
    calc _ = |φ * (b - a) + log x| := by congr 1; ring
      _ ≤ |φ * (b - a)| + |log x| := abs_add_le _ _
      _ < R := by linarith
  have es : B / 8 * d / (B / 8) = d := by field_simp
  refine ⟨c₀ + φ * (m - a), B / 8 * d, by positivity, by rw [es]; exact d₂, ?_, ⟨by linarith, hm, by linarith, by linarith, by rw [es]; exact d₁, fun b hb => ?_, fun b hb x hx => ?_,
    fun b hb x hx => ?_, fun b hb x hx => ?_⟩⟩
  · have := off m hm
    exact (near m _ ((inside m hm).trans_le (e₁.trans l₁)) (by rw [add_sub_cancel_left]; linarith)).2.2.le
  · rw [line]
    have := off b hb
    exact (small b _ ((inside b hb).trans_le (e₁.trans l₂)) (by rw [add_sub_cancel_left]; linarith)).le
  · obtain ⟨x0, hx'⟩ := dist_x b hb x f r₀ hx hf₁ (by linarith) l₀
    rw [at_x b hb x x0, le_div_iff₀ (by positivity)]
    have := low b _ ((inside b hb).trans_le (e₁.trans l₀)) hx'
    have x2 : x ^ 2 ≤ 9 / 4 := by nlinarith [(abs_le.mp hx).2]
    have := mul_le_mul_of_nonneg_left x2 (show 0 ≤ B / 8 by linarith)
    linarith
  · rw [es] at hx
    obtain ⟨x0, hx'⟩ := dist_x b hb x d r₁ hx (d₁.trans hf₁) (by linarith) l₁
    rw [at_x b hb x x0]
    have := abs_lt.mp (near b _ ((inside b hb).trans_le (e₁.trans l₁)) hx').1
    exact ⟨by linarith [this.1], by linarith [this.2]⟩
  · rw [es] at hx
    obtain ⟨x0, hx'⟩ := dist_x b hb x d r₁ hx (d₁.trans hf₁) (by linarith) l₁
    rw [at_x b hb x x0]
    have := abs_lt.mp (near b _ ((inside b hb).trans_le (e₁.trans l₁)) hx').2.1
    exact ⟨by linarith [this.1], by linarith [this.2]⟩

/-! ## The kinds -/

/-- At one shape, whose best rate is above 0: `EndKind` holds if the slope is not 0. -/
theorem end_kind (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a c₀ : ℝ} (ha : 0 < a) (h0 : rateSum rows a (exp c₀) = 0) (φ : ℝ)
    (hne : lineSum rows φ a (exp c₀) ≠ 0) : EndKind rows a (lineSum rows φ a (exp c₀)) := by
  have hB := bendSum_pos h hD ha (exp_pos c₀)
  have line : ∀ b ∈ Icc a a, lineK c₀ φ a b = exp c₀ := fun b hb => by rw [Icc_self, mem_singleton_iff] at hb; subst hb; simp [lineK]
  have one : ∀ x : ℝ, |x - 1| ≤ 0 → x = 1 := fun x hx => by have := abs_nonpos_iff.mp hx; linarith
  have at_a : ∀ b ∈ Icc a a, b = a := fun b hb => by simpa using hb
  refine ⟨φ, c₀, 0, bendSum rows a (exp c₀), 0, _, _, _, _, ⟨ha, ⟨le_rfl, le_rfl⟩, hB, one_pos, by simp, fun b hb => ?_, fun b hb x hx => ?_,
    fun b hb x hx => (?_ : _ ∈ Icc (sumRows rows fun row => row.bendsAlong φ a (exp c₀)) (sumRows rows fun row => row.bendsAlong φ a (exp c₀))),
    fun b hb x hx => (?_ : _ ∈ Icc (sumRows rows fun row => row.inRateMoves φ a (exp c₀)) (sumRows rows fun row => row.inRateMoves φ a (exp c₀)))⟩, rfl, ?_⟩
  · rw [line b hb, at_a b hb, h0, abs_zero]
  · rw [line b hb, at_a b hb, one x hx]; simp
  · rw [zero_div] at hx; rw [line b hb, at_a b hb, one x hx, one_mul]; exact ⟨le_rfl, le_rfl⟩
  · rw [zero_div] at hx; rw [line b hb, at_a b hb, one x hx, one_mul]; exact ⟨le_rfl, le_rfl⟩
  · rintro ⟨b, hb, q, -, t, ht, r, -, e⟩
    rw [at_a b hb] at e
    have : t = 0 := by simpa using ht
    rw [this] at e
    exact hne (by linarith)

/-- **A slope other than 0**: every stretch near enough to the shape is of the second kind. -/
theorem second_near (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a c₀ : ℝ} (ha : 0 < a) (h0 : rateSum rows a (exp c₀) = 0) {φ : ℝ}
    (hne : lineSum rows φ a (exp c₀) ≠ 0) : ∃ δ > 0, ∀ u v, u ≤ v → a - δ < u → v < a + δ → SecondKind rows u v := by
  obtain ⟨μ, hμ, f, hall⟩ := ranges_shrink h hD ha h0 φ
  set Q := sumRows rows fun row => row.bendsAlong φ a (exp c₀)
  set M := sumRows rows fun row => row.inRateMoves φ a (exp c₀)
  set D := lineSum rows φ a (exp c₀)
  have hN : 0 < 2 * (5 + 2 * |Q| + 2 * |M|) := by positivity
  set w := min (1 / 2) (|D| / (2 * (5 + 2 * |Q| + 2 * |M|))) with hw
  have w0 : 0 < w := lt_min (by norm_num) (div_pos (abs_pos.mpr hne) hN)
  have w₁ : w ≤ 1 / 2 := min_le_left _ _
  have w₂ : w * (2 * (5 + 2 * |Q| + 2 * |M|)) ≤ |D| := by rw [← le_div_iff₀ hN]; exact min_le_right _ _
  obtain ⟨δ, hδ, hall⟩ := hall w w0
  refine ⟨min δ (w / 2), lt_min hδ (half_pos w0), fun u v huv hu hv => ?_⟩
  have d₁ := min_le_left δ (w / 2)
  have d₂ := min_le_right δ (w / 2)
  obtain ⟨c, s, hs, hsw, hc, hdata⟩ := hall u v u ⟨le_rfl, huv⟩ (by linarith) (by linarith)
  refine ⟨φ, u, c, s, μ, f, _, _, _, _, hdata, ?_⟩
  rintro ⟨b, hb, q, hq, t, ht, r, hr, e⟩
  have p₀ : 0 ≤ s / μ := div_nonneg hs hμ.le
  have a₁ : |b - u| ≤ w := abs_le.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  have a₂ : |q| ≤ |Q| + w := by
    have := abs_le.mpr (⟨by linarith [hq.1], by linarith [hq.2]⟩ : -w ≤ q - Q ∧ q - Q ≤ w)
    calc |q| = |Q + (q - Q)| := by congr 1; ring
      _ ≤ _ := (abs_add_le _ _).trans (by linarith)
  have a₃ : |t| ≤ 2 * w := by
    have : s / μ / (1 - s / μ) ≤ 2 * w := by
      rw [div_le_iff₀ (by linarith)]; nlinarith
    exact abs_le.mpr ⟨by linarith [ht.1], by linarith [ht.2]⟩
  have a₄ : |r| ≤ |M| + w := by
    have := abs_le.mpr (⟨by linarith [hr.1], by linarith [hr.2]⟩ : -w ≤ r - M ∧ r - M ≤ w)
    calc |r| = |M + (r - M)| := by congr 1; ring
      _ ≤ _ := (abs_add_le _ _).trans (by linarith)
  have b₁ : |(b - u) * q| ≤ w * (|Q| + w) := by rw [abs_mul]; exact mul_le_mul a₁ a₂ (abs_nonneg _) w0.le
  have b₂ : |t * r| ≤ 2 * w * (|M| + w) := by rw [abs_mul]; exact mul_le_mul a₃ a₄ (abs_nonneg _) (by linarith)
  have b₃ : |D| ≤ w + w * (|Q| + w) + 2 * w * (|M| + w) := by
    have : D = -(lineSum rows φ u (exp c) - D) - (b - u) * q - t * r := by linarith
    rw [this]
    refine (abs_sub _ _).trans (add_le_add ((abs_sub _ _).trans (add_le_add ?_ b₁)) b₂)
    rwa [abs_neg]
  have := abs_pos.mpr hne
  nlinarith [mul_nonneg w0.le (abs_nonneg Q), mul_nonneg w0.le (abs_nonneg M), mul_le_mul_of_nonneg_left w₁ w0.le]

/-- **A slope of 0 and a second slope that is not 0**: every stretch near enough to the shape is of the third kind, if the slope is not 0 at its ends. (`ψ` is any line;
the second slope of `ℓ*` does not depend on it.) -/
theorem third_near (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a c₀ : ℝ} (ha : 0 < a) (h0 : rateSum rows a (exp c₀) = 0) {ψ : ℝ}
    (hne : curveBend rows ψ a (exp c₀) ≠ 0) : ∃ φ, ∃ δ > 0, ∀ u v, u ≤ v → a - δ < u → v < a + δ →
      (∀ k, 0 < k → rateSum rows u k = 0 → lineSum rows φ u k ≠ 0) → (∀ k, 0 < k → rateSum rows v k = 0 → lineSum rows φ v k ≠ 0) → ∃ L R, ThirdKind rows φ u v L R := by
  obtain ⟨φ, t₁, t₂⟩ := tangent_line h hD ha (exp_pos c₀) h0 ψ
  obtain ⟨μ, hμ, f, hall⟩ := ranges_shrink h hD ha h0 φ
  rw [t₁, t₂] at hall
  set Q := curveBend rows ψ a (exp c₀)
  have hQ := abs_pos.mpr hne
  set w := min (1 / 2) (min (|Q| / 4) (μ * |Q| / 16)) with hw
  have w0 : 0 < w := lt_min (by norm_num) (lt_min (by linarith) (by positivity))
  have w₁ : w ≤ 1 / 2 := min_le_left _ _
  have w₂ : w ≤ |Q| / 4 := (min_le_right _ _).trans (min_le_left _ _)
  have w₃ : w ≤ μ * |Q| / 16 := (min_le_right _ _).trans (min_le_right _ _)
  obtain ⟨δ, hδ, hall⟩ := hall w w0
  refine ⟨φ, δ, hδ, fun u v huv hu hv nu nv => ?_⟩
  obtain ⟨c, s, hs, hsw, -, hdata⟩ := hall u v u ⟨le_rfl, huv⟩ hu hv
  have ends : ∀ b ∈ Icc u v, (∀ k, 0 < k → rateSum rows b k = 0 → lineSum rows φ b k ≠ 0) → ∃ L, EndKind rows b L := fun b hb nb => by
    have b0 := hdata.start.trans_le hb.1
    obtain ⟨x, -, x0, hx⟩ := rate_near h b0 (lineK_pos c φ u b) hμ hdata.below hdata.delta (hdata.small b hb) (hdata.steep b hb)
    have p := mul_pos x0 (lineK_pos c φ u b)
    have e := exp_log p
    exact ⟨_, end_kind h hD b0 (c₀ := log (x * lineK c φ u b)) (by rw [e]; exact hx) φ (by rw [e]; exact nb _ p hx)⟩
  obtain ⟨L, hL⟩ := ends u ⟨le_rfl, huv⟩ nu
  obtain ⟨R, hR⟩ := ends v ⟨huv, le_rfl⟩ nv
  refine ⟨L, R, ⟨u, c, s, μ, f, _, _, _, _, hdata, ?_⟩, hL, hR⟩
  rintro ⟨q, hq, y, hy, e⟩
  have p₀ : 0 ≤ s / μ := div_nonneg hs hμ.le
  have top : max ((0 - w) ^ 2) ((0 + w) ^ 2) / ((1 - s / μ) ^ 2 * μ) ≤ |Q| / 4 := by
    have e₁ : max ((0 - w) ^ 2) ((0 + w) ^ 2) = w ^ 2 := by rw [zero_sub, neg_sq, zero_add, max_self]
    have e₂ : (1 / 4 : ℝ) ≤ (1 - s / μ) ^ 2 := by nlinarith
    rw [e₁, div_le_iff₀ (by positivity)]
    have e₃ : w ^ 2 ≤ μ * |Q| / 16 := by nlinarith
    have e₄ : |Q| / 4 * (1 / 4 * μ) ≤ |Q| / 4 * ((1 - s / μ) ^ 2 * μ) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right e₂ hμ.le) (by linarith)
    linarith
  have h₁ : |Q| ≤ w + |Q| / 4 := by
    have : Q = -(q - Q) - y := by linarith
    calc |Q| = |-(q - Q) - y| := by rw [← this]
      _ ≤ |-(q - Q)| + |y| := abs_sub _ _
      _ ≤ _ := add_le_add (by rw [abs_neg]; exact abs_le.mpr ⟨by linarith [hq.1], by linarith [hq.2]⟩) (by rw [abs_of_nonneg hy.1]; exact hy.2.trans top)
  linarith

end Surpyval.SolvedManyPeaksRanges

#print axioms Surpyval.SolvedManyPeaksRanges.ranges_shrink
#print axioms Surpyval.SolvedManyPeaksRanges.end_kind
#print axioms Surpyval.SolvedManyPeaksRanges.second_near
#print axioms Surpyval.SolvedManyPeaksRanges.third_near
