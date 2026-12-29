import SurpyvalProofs.TruncatedCharts
import SurpyvalProofs.TruncatedBoxSlope
import SurpyvalProofs.TruncatedGompCeilings
import SurpyvalProofs.GammaDirectKernel

/-!
# Windows without an end or a start, in the tail charts

For **Theorem 12** of `docs/proofs/truncated.rst`, chart 2, the logistic law and the largest value's in `(a, e)`, `x = e exp (-a y)`. The log of the chance to live past `y` is `log e - a y - H(x)`, that of having failed before it `-B(x)`, that of the density
`log a + log e - a y - φ(x)` (`logistic_pieces`, `largest_pieces`); `H`, `B` and `φ` have the first and second derivatives of the page's sizes (`Small`). So each piece has its ceiling along a step (`small_step`, `x_sizes`), and a row in such a window too (`open_running`,
`open_known`, `open_range`, `before_rows`, `open_failed`), without a bound of `X` over all the ages. `small_slope_e`, `small_slope_a`: how the slopes of a piece move along a step, for part (b). `hazard_slopes`, `hazard_running_slopes`: the same for the smallest value's law, in `(h, a)`.
`ages_slope`: next to the ages.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedOpenWindows

open TruncatedDefinitions TruncatedCharts TruncatedBox TruncatedTilt

/-- `G` on `x > 0` with its derivatives, of the sizes `k₁` and `k₂` at most. -/
structure Small (G G' G'' : ℝ → ℝ) (k₁ k₂ : ℝ) : Prop where
  one : ∀ x, 0 < x → HasDerivAt G (G' x) x
  two : ∀ x, 0 < x → HasDerivAt G' (G'' x) x
  size₁ : ∀ x, 0 < x → |G' x| ≤ k₁
  size₂ : ∀ x, 0 < x → |G'' x| ≤ k₂

/-- `log (1 + x)`: 1 and 1. -/
lemma small_log : Small (fun x => log (1 + x)) (fun x => 1 / (1 + x)) (fun x => -(1 / (1 + x) ^ 2)) 1 1 where
  one x hx := ((hasDerivAt_id x).const_add 1).log (by simp only [id]; linarith)
  two x hx := by
    have := ((hasDerivAt_id x).const_add 1).inv (by simp only [id]; linarith)
    simp only [one_div]
    exact this.congr_deriv (by simp only [id]; field_simp)
  size₁ x hx := by rw [abs_of_pos (by positivity), div_le_one (by linarith)]; linarith
  size₂ x hx := by rw [abs_neg, abs_of_pos (by positivity), div_le_one (by positivity)]; nlinarith

/-- `x`: 1 and 0. -/
lemma small_id : Small (fun x => x) (fun _ => 1) (fun _ => 0) 1 0 where
  one x _ := hasDerivAt_id x
  two x _ := hasDerivAt_const x _
  size₁ _ _ := by simp
  size₂ _ _ := by simp

/-- `2 log (1 + x)`: 2 and 2. -/
lemma small_double : Small (fun x => 2 * log (1 + x)) (fun x => 2 * (1 / (1 + x))) (fun x => 2 * -(1 / (1 + x) ^ 2)) 2 2 where
  one x hx := (small_log.one x hx).const_mul 2
  two x hx := (small_log.two x hx).const_mul 2
  size₁ x hx := by rw [abs_mul, abs_two]; linarith [small_log.size₁ x hx]
  size₂ x hx := by rw [abs_mul, abs_two]; linarith [small_log.size₂ x hx]

/-- `-log ((1 - exp (-x)) / x)`: 1/2 and 1/12. -/
lemma small_share : Small (fun x => -log ((1 - exp (-x)) / x)) (fun x => 1 - GammaDirectKernel.eta x) (fun x => -GammaDirectKernel.etaSlope x) (1 / 2) (1 / 12) where
  one x hx := by
    have p := GammaDirectKernel.one_sub_exp_pos hx
    have d : HasDerivAt (fun x : ℝ => 1 - exp (-x)) (exp (-x)) x := by simpa using ((hasDerivAt_neg x).exp).const_sub 1
    refine (((d.div (hasDerivAt_id x) hx.ne').log (div_pos p hx).ne').neg).congr_deriv ?_
    simp only [Pi.div_apply, id, GammaDirectKernel.eta]
    have := p.ne'; have := hx.ne'
    field_simp; ring
  two x hx := (GammaDirectKernel.hasDerivAt_eta hx).const_sub 1
  size₁ x hx := by
    -- `eta` is between 1/2 and 1
    rw [abs_le]; constructor <;> linarith [GammaDirectKernel.eta_lt_one hx, GammaDirectKernel.half_lt_eta hx]
  size₂ x hx := by rw [abs_neg, abs_of_pos (GammaDirectKernel.etaSlope_pos hx)]; exact GammaDirectKernel.etaSlope_le hx

/-! ## The pieces of a row -/

/-- The logs of the chance to live past `y`, to have failed before it, and of the density. -/
structure Pieces (L : Law) (H B φ : ℝ → ℝ) : Prop where
  live : ∀ a e y : ℝ, 0 < e → log (1 - L.upTo a (-log e) (y : EReal)) = log e - a * y - H (e * exp (-(a * y)))
  failed : ∀ a e y : ℝ, 0 < e → log (L.upTo a (-log e) (y : EReal)) = -B (e * exp (-(a * y)))
  dens : ∀ a e y : ℝ, 0 < a → 0 < e → log (L.dens a (-log e) y) = log a + log e + (-(a * y) - φ (e * exp (-(a * y))))

lemma place_e {a e y : ℝ} (he : 0 < e) : exp (-(a * y + -log e)) = e * exp (-(a * y)) := by rw [neg_add, neg_neg, exp_add, exp_log he]; ring

lemma logistic_pieces : Pieces logistic (fun x => log (1 + x)) (fun x => log (1 + x)) (fun x => 2 * log (1 + x)) where
  live a e y he := by
    have x0 : 0 < e * exp (-(a * y)) := by positivity
    simp only [Law.upTo_coe, logistic]
    rw [place_e he, show 1 - 1 / (1 + e * exp (-(a * y))) = e * exp (-(a * y)) / (1 + e * exp (-(a * y))) by field_simp; ring, log_div x0.ne' (by positivity), log_mul he.ne' (exp_pos _).ne', log_exp]; ring
  failed a e y he := by simp only [Law.upTo_coe, logistic]; rw [place_e he, one_div, log_inv]
  dens a e y ha he := by
    obtain ⟨-, h⟩ := logistic_tail ha he
    rw [h, log_mul (by positivity) (exp_pos _).ne', log_exp, log_mul ha.ne' he.ne']

lemma largest_pieces : Pieces largest (fun x => -log ((1 - exp (-x)) / x)) (fun x => x) (fun x => x) where
  live a e y he := by
    have x0 : 0 < e * exp (-(a * y)) := by positivity
    simp only [Law.upTo_coe, largest]
    rw [place_e he, log_div (GammaDirectKernel.one_sub_exp_pos x0).ne' x0.ne', log_mul he.ne' (exp_pos _).ne', log_exp]; ring
  failed a e y he := by simp only [Law.upTo_coe, largest]; rw [place_e he, log_exp]
  dens a e y ha he := by
    obtain ⟨-, h⟩ := largest_tail ha he
    rw [h, log_mul (by positivity) (exp_pos _).ne', log_exp, log_mul ha.ne' he.ne']

/-! ## Along a step -/

/-- The box: `a` is at least `a₁` and `e` from 0 to `e₂` all along the step. -/
structure Within (a e da de a₁ e₂ : ℝ) : Prop where
  low : ∀ s ∈ Icc (0 : ℝ) 1, a₁ ≤ a + s * da
  pos : ∀ s ∈ Icc (0 : ℝ) 1, 0 < e + s * de
  high : ∀ s ∈ Icc (0 : ℝ) 1, e + s * de ≤ e₂

/-- SurPyval's `d` and `dd`: the most of the first and the second derivative of `x` at the age `y`. -/
noncomputable def d₁ (a₁ e₂ da de y : ℝ) : ℝ := exp (-(a₁ * y)) * (|de| + e₂ * (y * |da|))
noncomputable def d₂ (a₁ e₂ da de y : ℝ) : ℝ := exp (-(a₁ * y)) * (2 * (y * |da|) * |de| + e₂ * (y * |da|) ^ 2)

variable {a e da de a₁ e₂ : ℝ}

theorem x_sizes (h : Within a e da de a₁ e₂) {y : ℝ} (hy : 0 ≤ y) {s : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) :
    0 < xOf a e da de y s ∧ |xOf₁ a e da de y s| ≤ d₁ a₁ e₂ da de y ∧ |xOf₂ a e da de y s| ≤ d₂ a₁ e₂ da de y := by
  have e0 := h.pos s hs
  have e1 := h.high s hs
  have u : exp (-((a + s * da) * y)) ≤ exp (-(a₁ * y)) := exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right (h.low s hs) hy))
  have yd : |y * da| = y * |da| := by rw [abs_mul, abs_of_nonneg hy]
  have yd0 : 0 ≤ y * |da| := by positivity
  refine ⟨mul_pos e0 (exp_pos _), ?_, ?_⟩
  · unfold xOf₁ d₁
    rw [abs_mul, abs_of_pos (exp_pos _), mul_comm]
    refine mul_le_mul u ((abs_sub _ _).trans ?_) (abs_nonneg _) (exp_pos _).le
    rw [abs_mul, abs_of_pos e0, yd]; have := mul_le_mul_of_nonneg_right e1 yd0; linarith
  · unfold xOf₂ d₂
    rw [abs_mul, abs_of_pos (exp_pos _), mul_comm]
    refine mul_le_mul u ((abs_sub _ _).trans ?_) (abs_nonneg _) (exp_pos _).le
    rw [abs_mul, abs_of_pos e0, abs_mul, abs_mul, abs_two, yd, abs_pow, yd]; have := mul_le_mul_of_nonneg_right e1 (sq_nonneg (y * |da|)); linarith

variable {G G' G'' : ℝ → ℝ} {k₁ k₂ : ℝ}

/-- **A piece along a step**: what is left by Taylor's theorem is at most half of `k₂ d² + k₁ dd`, on both sides. -/
theorem small_step (hG : Small G G' G'' k₁ k₂) (h : Within a e da de a₁ e₂) {y : ℝ} (hy : 0 ≤ y) :
    |2 * (G (xOf a e da de y 1) - G (xOf a e da de y 0) - G' (xOf a e da de y 0) * xOf₁ a e da de y 0)| ≤ k₂ * d₁ a₁ e₂ da de y ^ 2 + k₁ * d₂ a₁ e₂ da de y := by
  have q := fun s hs => x_sizes h hy (s := s) hs
  have hb : ∀ s ∈ Icc (0 : ℝ) 1, |G'' (xOf a e da de y s) * xOf₁ a e da de y s ^ 2 + G' (xOf a e da de y s) * xOf₂ a e da de y s| ≤ k₂ * d₁ a₁ e₂ da de y ^ 2 + k₁ * d₂ a₁ e₂ da de y := fun s hs => by
    obtain ⟨x0, x1, x2⟩ := q s hs
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_pow]
    have g1 := hG.size₁ _ x0; have g2 := hG.size₂ _ x0
    exact add_le_add (mul_le_mul g2 (by gcongr) (by positivity) ((abs_nonneg _).trans g2)) (mul_le_mul g1 x2 (abs_nonneg _) ((abs_nonneg _).trans g1))
  have := taylor_rest (g := fun s => G (xOf a e da de y s)) (g' := fun s => G' (xOf a e da de y s) * xOf₁ a e da de y s) (g'' := fun s => G'' (xOf a e da de y s) * xOf₁ a e da de y s ^ 2 + G' (xOf a e da de y s) * xOf₂ a e da de y s)
    (fun s hs => HasDerivAt.comp (h₂ := G) (h := xOf a e da de y) s (hG.one _ (q s hs).1) (x_one a e da de y s))
    (fun s hs => ((HasDerivAt.comp (h₂ := G') (h := xOf a e da de y) s (hG.two _ (q s hs).1) (x_one a e da de y s)).fun_mul (x_two a e da de y s)).congr_deriv (by simp only [Function.comp_apply]; ring))
    fun s hs => abs_le.mp (hb s hs)
  exact abs_le.mpr this

/-- The slope of a piece in the direction of the step, at the centre. -/
noncomputable def pieceSlope (G' : ℝ → ℝ) (a e da de y : ℝ) : ℝ := G' (xOf a e da de y 0) * xOf₁ a e da de y 0

/-- The part of a piece's ceiling that is of the second order. -/
noncomputable def cost (k₁ k₂ a₁ e₂ da de y : ℝ) : ℝ := k₂ * d₁ a₁ e₂ da de y ^ 2 + k₁ * d₂ a₁ e₂ da de y

/-- What the step ends at. -/
lemma x_ends (a e da de y : ℝ) : xOf a e da de y 0 = e * exp (-(a * y)) ∧ xOf a e da de y 1 = (e + de) * exp (-((a + da) * y)) := by simp [xOf]

section rows
variable {L : Law} {H H' H'' B φ φ' φ'' : ℝ → ℝ} {s₁ s₂ c₁ c₀ l : ℝ} (hL : Pieces L H B φ) (hH : Small H H' H'' s₁ s₂) (hφ : Small φ φ' φ'' c₁ c₀) (h : Within a e da de a₁ e₂) (h0 : 0 < a) (h1 : 0 < a + da) (hl : 0 ≤ l)
include hL hH h h0 h1 hl

omit h0 h1 hl in
lemma live_floor {p : ℝ} (hp : 0 ≤ p) : |log (1 - L.upTo (a + da) (-log (e + de)) (p : EReal)) - log (1 - L.upTo a (-log e) (p : EReal)) - (log (e + de) - log e - da * p - pieceSlope H' a e da de p)| ≤ cost s₁ s₂ a₁ e₂ da de p / 2 := by
  have e0 := h.pos 0 (by simp); have e1 := h.pos 1 (by simp)
  simp only [zero_mul, add_zero, one_mul] at e0 e1
  have k := small_step hH h hp
  obtain ⟨x0, x1⟩ := x_ends a e da de p
  rw [hL.live _ _ _ e1, hL.live _ _ _ e0, ← x1, ← x0]
  have : log (e + de) - (a + da) * p - H (xOf a e da de p 1) - (log e - a * p - H (xOf a e da de p 0)) - (log (e + de) - log e - da * p - pieceSlope H' a e da de p) = -(2 * (H (xOf a e da de p 1) - H (xOf a e da de p 0) - H' (xOf a e da de p 0) * xOf₁ a e da de p 0)) / 2 := by unfold pieceSlope; ring
  rw [this, abs_div, abs_neg, abs_two]; unfold cost; linarith

/-- **A unit still running after `p`** in a window from `l` without an end. -/
theorem open_running {p : ℝ} (hp : 0 ≤ p) :
    L.add (a + da) (-log (e + de)) ⟨.within p ⊤, l, ⊤, 1⟩ ≤ L.add a (-log e) ⟨.within p ⊤, l, ⊤, 1⟩ + (-(da * (p - l)) - pieceSlope H' a e da de p + pieceSlope H' a e da de l) + (cost s₁ s₂ a₁ e₂ da de p + cost s₁ s₂ a₁ e₂ da de l) / 2 := by
  have k1 := abs_le.mp (live_floor hL hH h hp)
  have k2 := abs_le.mp (live_floor hL hH h hl)
  simp only [Law.add, Law.seen, Law.chance, Law.upTo_top, one_mul]
  linarith [k1.2, k2.1]

include hφ

omit hH hl in
/-- The density at `y`, the top of an exact failure's row. -/
lemma known_top {y : ℝ} (hy : 0 ≤ y) :
    log (L.dens (a + da) (-log (e + de)) y) ≤ log (L.dens a (-log e) y) + (log (e + de) - log e) + (da / a - da * y - pieceSlope φ' a e da de y) + cost c₁ c₀ a₁ e₂ da de y / 2 := by
  have e0 := h.pos 0 (by simp); have e1 := h.pos 1 (by simp)
  simp only [zero_mul, add_zero, one_mul] at e0 e1
  have k := abs_le.mp (small_step hφ h hy)
  obtain ⟨x0, x1⟩ := x_ends a e da de y
  have lg : log (a + da) ≤ log a + da / a := by
    have := log_le_sub_one_of_pos (show 0 < (a + da) / a by positivity)
    rw [log_div h1.ne' h0.ne', add_div, div_self h0.ne'] at this; linarith
  rw [hL.dens _ _ _ h1 e1, hL.dens _ _ _ h0 e0, ← x1, ← x0]
  unfold pieceSlope cost
  linarith [k.1]

omit hH hl in
/-- The chance of a range from `p` to `q`: `α` and `β` bound the first derivative of `ψ` on it, `hi` the second, as in (2). -/
lemma range_top {p q α β hi : ℝ} (hpq : p < q) (hb : ∀ y ∈ Ioo p q, -(da * y) - pieceSlope φ' a e da de y ∈ Icc α β) (hr : ∀ y ∈ Ioo p q, cost c₁ c₀ a₁ e₂ da de y ≤ hi) (hp : 0 ≤ p) :
    log (L.chance (a + da) (-log (e + de)) p q) ≤ log (L.chance a (-log e) p q) + (log (e + de) - log e) +
      (da / a + mean (stretch p q) (fun y => exp (-(a * y) - φ (e * exp (-(a * y))))) fun y => -(da * y) - pieceSlope φ' a e da de y) + ((β - α) ^ 2 / 4 + hi) / 2 := by
  have e0 := h.pos 0 (by simp); have e1 := h.pos 1 (by simp)
  simp only [zero_mul, add_zero, one_mul] at e0 e1
  have lg : log (a + da) ≤ log a + da / a := by
    have := log_le_sub_one_of_pos (show 0 < (a + da) / a by positivity)
    rw [log_div h1.ne' h0.ne', add_div, div_self h0.ne'] at this; linarith
  have hpq' := EReal.coe_lt_coe_iff.mpr hpq
  have ch : ∀ a e : ℝ, 0 < a → 0 < e → InChart L a (-log e) (a * e) fun y => -(a * y) - φ (e * exp (-(a * y))) := fun a e ha he => ⟨by positivity, fun y => by
    have := hL.dens a e y ha he
    rw [← exp_log (L.dens_pos ha _ y), this, exp_add, exp_add, exp_log ha, exp_log he]⟩
  obtain ⟨i0, m0, p0⟩ := chart_mass (ch a e h0 e0) h0 p hpq'
  obtain ⟨i1, m1, p1⟩ := chart_mass (ch _ _ h1 e1) h1 p hpq'
  have es : stretch (p : EReal) (q : EReal) = Ioo p q := by ext y; simp only [stretch, mem_ofPred_eq, EReal.coe_lt_coe_iff, mem_Ioo]
  have cφ₀ : ContinuousOn φ (Ioi 0) := fun x hx => (hφ.one x hx).continuousAt.continuousWithinAt
  have cφ : ContinuousOn φ' (Ioi 0) := fun x hx => (hφ.two x hx).continuousAt.continuousWithinAt
  have cx : Continuous fun y => e * exp (-(a * y)) := by fun_prop
  have px : ∀ y, e * exp (-(a * y)) ∈ Ioi (0 : ℝ) := fun y => mem_Ioi.mpr (by positivity)
  have l1 : Continuous fun y : ℝ => -(a * y) := by fun_prop
  have l2 : Continuous fun y : ℝ => -(da * y) := by fun_prop
  have mψ : Measurable fun y => -(a * y) - φ (e * exp (-(a * y))) := (l1.sub (cφ₀.comp_continuous cx px)).measurable
  have mf : Measurable fun y => -(da * y) - pieceSlope φ' a e da de y := by
    have c1 : Continuous fun y => xOf₁ a e da de y 0 := by unfold xOf₁; fun_prop
    have c2 : Continuous fun y => φ' (xOf a e da de y 0) := by simp only [(x_ends a e da de _).1]; exact cφ.comp_continuous cx px
    exact (l2.sub (c2.mul c1)).measurable
  have le := mass_le (ψ₀ := fun y => -(a * y) - φ (e * exp (-(a * y)))) (ψ₁ := fun y => -((a + da) * y) - φ ((e + de) * exp (-((a + da) * y)))) (f := fun y => -(da * y) - pieceSlope φ' a e da de y) (hi := hi) (α := α) (β := β) (isOpen_stretch _ _).measurableSet mψ mf p0 i0
    (fun y hy => by
      rw [es] at hy
      have k := abs_le.mp (small_step hφ h (hp.trans hy.1.le))
      obtain ⟨x0, x1⟩ := x_ends a e da de y
      have := hr y hy
      rw [← x1, ← x0]; unfold pieceSlope; unfold cost at this; linarith [k.1]) (fun y hy => by rw [es] at hy; exact hb y hy)
  have lm := log_le_log p1 le
  rw [log_mul p0.ne' (exp_pos _).ne', log_exp] at lm
  rw [m1, m0, log_mul (by positivity) p1.ne', log_mul (by positivity) p0.ne', log_mul h1.ne' e1.ne', log_mul h0.ne' e0.ne']
  linarith

/-- **An exact failure at `y`** there. -/
theorem open_known {y : ℝ} (hy : 0 ≤ y) :
    L.add (a + da) (-log (e + de)) ⟨.at y, l, ⊤, 1⟩ ≤ L.add a (-log e) ⟨.at y, l, ⊤, 1⟩ + (da / a - da * (y - l) - pieceSlope φ' a e da de y + pieceSlope H' a e da de l) + (cost c₁ c₀ a₁ e₂ da de y + cost s₁ s₂ a₁ e₂ da de l) / 2 := by
  have k2 := abs_le.mp (live_floor hL hH h hl)
  have k := known_top hL hφ h h0 h1 hy
  simp only [Law.add, Law.seen, Law.chance, Law.upTo_top, one_mul]
  linarith [k2.1]

/-- **A range from `p` to `q`** there. -/
theorem open_range {p q α β hi : ℝ} (hpq : p < q) (hb : ∀ y ∈ Ioo p q, -(da * y) - pieceSlope φ' a e da de y ∈ Icc α β) (hr : ∀ y ∈ Ioo p q, cost c₁ c₀ a₁ e₂ da de y ≤ hi) (hp : 0 ≤ p) :
    L.add (a + da) (-log (e + de)) ⟨.within p q, l, ⊤, 1⟩ ≤ L.add a (-log e) ⟨.within p q, l, ⊤, 1⟩ +
      (da / a + da * l + (mean (stretch p q) (fun y => exp (-(a * y) - φ (e * exp (-(a * y))))) fun y => -(da * y) - pieceSlope φ' a e da de y) + pieceSlope H' a e da de l) + ((β - α) ^ 2 / 4 + hi + cost s₁ s₂ a₁ e₂ da de l) / 2 := by
  have k2 := abs_le.mp (live_floor hL hH h hl)
  have k := range_top hL hφ h h0 h1 hpq hb hr hp
  simp only [Law.add, Law.seen, one_mul]
  simp only [Law.chance, Law.upTo_top] at *
  linarith [k2.1]

omit hH hl in
/-- **The same rows where the window has no start**, and an end `r` or none: `log e` is concave too, so its slope is that at the centre. In the place of the window's chance to live past `l` stands that to have failed by `r`. -/
theorem before_rows {B' B'' : ℝ → ℝ} {g₁ g₂ r : ℝ} (hB : Small B B' B'' g₁ g₂) (hr0 : 0 ≤ r) :
    (∀ y : ℝ, 0 ≤ y → L.add (a + da) (-log (e + de)) ⟨.at y, ⊥, r, 1⟩ ≤ L.add a (-log e) ⟨.at y, ⊥, r, 1⟩ + (da / a + de / e - da * y - pieceSlope φ' a e da de y + pieceSlope B' a e da de r) + (cost c₁ c₀ a₁ e₂ da de y + cost g₁ g₂ a₁ e₂ da de r) / 2) ∧
      ∀ p q α β hi : ℝ, p < q → (∀ y ∈ Ioo p q, -(da * y) - pieceSlope φ' a e da de y ∈ Icc α β) → (∀ y ∈ Ioo p q, cost c₁ c₀ a₁ e₂ da de y ≤ hi) → 0 ≤ p →
        L.add (a + da) (-log (e + de)) ⟨.within p q, ⊥, r, 1⟩ ≤ L.add a (-log e) ⟨.within p q, ⊥, r, 1⟩ +
          (da / a + de / e + (mean (stretch p q) (fun y => exp (-(a * y) - φ (e * exp (-(a * y))))) fun y => -(da * y) - pieceSlope φ' a e da de y) + pieceSlope B' a e da de r) + ((β - α) ^ 2 / 4 + hi + cost g₁ g₂ a₁ e₂ da de r) / 2 := by
  have e0 := h.pos 0 (by simp); have e1 := h.pos 1 (by simp)
  simp only [zero_mul, add_zero, one_mul] at e0 e1
  have le : log (e + de) - log e ≤ de / e := by
    have := log_le_sub_one_of_pos (show 0 < (e + de) / e by positivity)
    rw [log_div e1.ne' e0.ne', add_div, div_self e0.ne'] at this; linarith
  have kr := abs_le.mp (small_step hB h hr0)
  obtain ⟨z0, z1⟩ := x_ends a e da de r
  have den : log (L.chance a (-log e) ⊥ r) - log (L.chance (a + da) (-log (e + de)) ⊥ r) ≤ pieceSlope B' a e da de r + cost g₁ g₂ a₁ e₂ da de r / 2 := by
    simp only [Law.chance, Law.upTo_bot, sub_zero]
    rw [hL.failed _ _ _ e1, hL.failed _ _ _ e0, ← z1, ← z0]
    unfold pieceSlope cost; linarith [kr.2]
  refine ⟨fun y hy => ?_, fun p q α β hi hpq hb hr hp => ?_⟩
  · have k := known_top hL hφ h h0 h1 hy
    simp only [Law.add, Law.seen, one_mul]; linarith
  · have k := range_top hL hφ h h0 h1 hpq hb hr hp
    simp only [Law.add, Law.seen, one_mul]; linarith
end rows

/-- **A unit only found failed by `q`** in a window without a start that ends at `r`: with `B` in the place of `H`. -/
theorem open_failed {L : Law} {H B B' B'' φ : ℝ → ℝ} {g₁ g₂ q r : ℝ} (hL : Pieces L H B φ) (hB : Small B B' B'' g₁ g₂) (h : Within a e da de a₁ e₂) (hq : 0 ≤ q) (hr : 0 ≤ r) :
    L.add (a + da) (-log (e + de)) ⟨.within ⊥ q, ⊥, r, 1⟩ ≤ L.add a (-log e) ⟨.within ⊥ q, ⊥, r, 1⟩ + (-pieceSlope B' a e da de q + pieceSlope B' a e da de r) + (cost g₁ g₂ a₁ e₂ da de q + cost g₁ g₂ a₁ e₂ da de r) / 2 := by
  have e0 := h.pos 0 (by simp); have e1 := h.pos 1 (by simp)
  simp only [zero_mul, add_zero, one_mul] at e0 e1
  have k := abs_le.mp (small_step hB h hq)
  have k' := abs_le.mp (small_step hB h hr)
  obtain ⟨x0, x1⟩ := x_ends a e da de q
  obtain ⟨z0, z1⟩ := x_ends a e da de r
  simp only [Law.add, Law.seen, Law.chance, Law.upTo_bot, sub_zero, one_mul]
  rw [hL.failed _ _ _ e1, hL.failed _ _ _ e0, hL.failed _ _ _ e1, hL.failed _ _ _ e0, ← x1, ← x0, ← z1, ← z0]
  unfold pieceSlope cost; linarith [k.1, k'.2]

/-! ## How the slopes of a piece move, for part (b) -/

/-- **The slope of a piece in `e`** is `G'(x) exp (-a y)`; along a step it moves at most at the rate `exp (-a₁ y) (k₂ d + k₁ y |da|)`. -/
theorem small_slope_e (hG : Small G G' G'' k₁ k₂) (h : Within a e da de a₁ e₂) {y : ℝ} (hy : 0 ≤ y) {s : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) :
    ∃ m, HasDerivAt (fun s => G' (xOf a e da de y s) * exp (-((a + s * da) * y))) m s ∧ |m| ≤ exp (-(a₁ * y)) * (k₂ * d₁ a₁ e₂ da de y + k₁ * (y * |da|)) := by
  obtain ⟨x0, x1, -⟩ := x_sizes h hy hs
  have k : HasDerivAt (fun s => exp (-((a + s * da) * y))) (exp (-((a + s * da) * y)) * -(da * y)) s := ((moves a da s).mul_const y).neg.exp
  refine ⟨_, (HasDerivAt.comp (h₂ := G') (h := xOf a e da de y) s (hG.two _ x0) (x_one a e da de y s)).fun_mul k, ?_⟩
  have g1 := hG.size₁ _ x0; have g2 := hG.size₂ _ x0
  have u : exp (-((a + s * da) * y)) ≤ exp (-(a₁ * y)) := exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right (h.low s hs) hy))
  have eq : G'' (xOf a e da de y s) * xOf₁ a e da de y s * exp (-((a + s * da) * y)) + G' (xOf a e da de y s) * (exp (-((a + s * da) * y)) * -(da * y)) = exp (-((a + s * da) * y)) * (G'' (xOf a e da de y s) * xOf₁ a e da de y s - G' (xOf a e da de y s) * (y * da)) := by ring
  simp only [Function.comp_apply]
  rw [eq, abs_mul, abs_of_pos (exp_pos _)]
  refine mul_le_mul u ((abs_sub _ _).trans ?_) (abs_nonneg _) (exp_pos _).le
  rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg hy]
  exact add_le_add (mul_le_mul g2 x1 (abs_nonneg _) ((abs_nonneg _).trans g2)) (mul_le_mul_of_nonneg_right g1 (by positivity))

/-- **And in `a`**, `-y x G'(x)`: at most at the rate `y (k₂ x₀ + k₁) d`, `x₀ = e₂ exp (-a₁ y)`. -/
theorem small_slope_a (hG : Small G G' G'' k₁ k₂) (h : Within a e da de a₁ e₂) {y : ℝ} (hy : 0 ≤ y) {s : ℝ} (hs : s ∈ Icc (0 : ℝ) 1) :
    ∃ m, HasDerivAt (fun s => -(y * (xOf a e da de y s * G' (xOf a e da de y s)))) m s ∧ |m| ≤ y * ((k₂ * (e₂ * exp (-(a₁ * y))) + k₁) * d₁ a₁ e₂ da de y) := by
  obtain ⟨x0, x1, -⟩ := x_sizes h hy hs
  refine ⟨_, (((x_one a e da de y s).fun_mul (HasDerivAt.comp (h₂ := G') (h := xOf a e da de y) s (hG.two _ x0) (x_one a e da de y s))).const_mul y).fun_neg, ?_⟩
  have g1 := hG.size₁ _ x0; have g2 := hG.size₂ _ x0
  have u : xOf a e da de y s ≤ e₂ * exp (-(a₁ * y)) := mul_le_mul (h.high s hs) (exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right (h.low s hs) hy))) (exp_pos _).le ((h.pos s hs).le.trans (h.high s hs))
  simp only [Function.comp_apply]
  rw [abs_neg, abs_mul, abs_of_nonneg hy]
  refine mul_le_mul_of_nonneg_left ?_ hy
  have eq : xOf₁ a e da de y s * G' (xOf a e da de y s) + xOf a e da de y s * (G'' (xOf a e da de y s) * xOf₁ a e da de y s) = (xOf a e da de y s * G'' (xOf a e da de y s) + G' (xOf a e da de y s)) * xOf₁ a e da de y s := by ring
  have k20 : 0 ≤ k₂ := (abs_nonneg _).trans g2
  rw [eq, abs_mul]
  refine mul_le_mul ((abs_add_le _ _).trans (add_le_add ?_ g1)) x1 (abs_nonneg _) (by have := (abs_nonneg _).trans g1; have := x0.le.trans u; positivity)
  rw [abs_mul, abs_of_pos x0, mul_comm]; exact mul_le_mul g2 u x0.le k20

/-- **Next to the ages**, a window with one limit `y`: the slope in `a` of a function `T` of the place is `y T'(z)`, in the other coordinate `T'(z)`, and they move by `T''(z) dz`, times `y` in `a`. -/
theorem ages_slope {T' T'' : ℝ → ℝ} (h2 : ∀ z, HasDerivAt T' (T'' z) z) (z dz y s : ℝ) : HasDerivAt (fun s => y * T' (z + s * dz)) (y * (T'' (z + s * dz) * dz)) s :=
  (HasDerivAt.comp (h₂ := T') (h := fun s => z + s * dz) s (h2 _) (moves z dz s)).const_mul y

/-! ## The smallest value's tail, in `(h, a)` -/

/-- The slopes of `h ∫ exp (a x)` in `h` and in `a`, and how they move along a step. A row in a window without an end is made of that (`gompertz_open_rows`, which is the smallest value's law too for ages from 0 on). -/
theorem hazard_slopes (a h da dh l p σ : ℝ) :
    HasDerivAt (fun σ => ∫ x in Ioo l p, exp ((a + σ * da) * x)) (∫ x in Ioo l p, x * da * exp ((a + σ * da) * x)) σ ∧
      HasDerivAt (fun σ => ∫ x in Ioo l p, (h + σ * dh) * (x * exp ((a + σ * da) * x))) (∫ x in Ioo l p, (dh * x + (h + σ * dh) * (x ^ 2 * da)) * exp ((a + σ * da) * x)) σ := by
  have ex : ∀ σ x : ℝ, HasDerivAt (fun σ : ℝ => exp ((a + σ * da) * x)) (exp ((a + σ * da) * x) * (da * x)) σ := fun σ x => ((moves a da σ).mul_const x).exp
  constructor
  · exact TruncatedBoxSlope.under_integral (K := fun σ x => exp ((a + σ * da) * x)) (K' := fun σ x => x * da * exp ((a + σ * da) * x)) (fun σ x => (ex σ x).congr_deriv (by ring)) (by fun_prop) (by fun_prop) l p σ
  · exact TruncatedBoxSlope.under_integral (K := fun σ x => (h + σ * dh) * (x * exp ((a + σ * da) * x))) (K' := fun σ x => (dh * x + (h + σ * dh) * (x ^ 2 * da)) * exp ((a + σ * da) * x))
      (fun σ x => ((moves h dh σ).fun_mul ((ex σ x).const_mul x)).congr_deriv (by ring)) (by fun_prop) (by fun_prop) l p σ

/-- **A unit still running** loses there at least `p - l` a unit of `h`, and `h (p - l) (p + l) / 2` a unit of `a`. -/
theorem hazard_running_slopes {a l p : ℝ} (ha : 0 ≤ a) (hl : 0 ≤ l) (hlp : l ≤ p) : p - l ≤ ∫ x in Ioo l p, exp (a * x) ∧ (p - l) * (p + l) / 2 ≤ ∫ x in Ioo l p, x * exp (a * x) := by
  have c1 : Continuous fun x : ℝ => exp (a * x) := by fun_prop
  have c2 : Continuous fun x : ℝ => x * exp (a * x) := by fun_prop
  simp only [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hlp]
  constructor
  · have := intervalIntegral.integral_mono_on hlp ((continuous_const (y := (1 : ℝ))).intervalIntegrable (μ := volume) _ _) (c1.intervalIntegrable _ _) fun x hx => one_le_exp (mul_nonneg ha (hl.trans hx.1))
    simpa using this
  · have := intervalIntegral.integral_mono_on hlp (continuous_id.intervalIntegrable (μ := volume) _ _) (c2.intervalIntegrable _ _) fun x hx => le_mul_of_one_le_right (hl.trans hx.1) (one_le_exp (mul_nonneg ha (hl.trans hx.1)))
    simp only [id, integral_id] at this; linarith

end Surpyval.TruncatedOpenWindows

#print axioms Surpyval.TruncatedOpenWindows.logistic_pieces
#print axioms Surpyval.TruncatedOpenWindows.largest_pieces
#print axioms Surpyval.TruncatedOpenWindows.small_share
#print axioms Surpyval.TruncatedOpenWindows.small_step
#print axioms Surpyval.TruncatedOpenWindows.open_running
#print axioms Surpyval.TruncatedOpenWindows.open_known
#print axioms Surpyval.TruncatedOpenWindows.open_range
#print axioms Surpyval.TruncatedOpenWindows.before_rows
#print axioms Surpyval.TruncatedOpenWindows.open_failed
#print axioms Surpyval.TruncatedOpenWindows.small_slope_e
#print axioms Surpyval.TruncatedOpenWindows.small_slope_a
#print axioms Surpyval.TruncatedOpenWindows.hazard_slopes
#print axioms Surpyval.TruncatedOpenWindows.hazard_running_slopes
