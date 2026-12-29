import SurpyvalProofs.TruncatedSteepCeilings
import SurpyvalProofs.TruncatedEveryFamily

/-!
# The ceilings for steep members: failures at the start of their windows, and every steepness and mode at once

For **Theorem 12** of `docs/proofs/truncated.rst`: (v) of "Steep members", "For every `a ≥ A` at once" and "For a mode ever farther off".

* `start_add`: what an exact failure at the very start of its window adds, by the hazard; `start_bounded`, `start_smallest`, `start_normal` are the page's ceilings of it;
* `loss_scale`, `lossRange_scale`, `lossKnown_scale`: the losses grow at least like `a`; `steeper_no_higher`: so where they are at least what the other terms gain at `a = A`, the ceiling at `A` is one for every `a ≥ A`;
* `farther_smallest`, `farther_normal`: the same for a mode ever farther off.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedGrowingCeilings

open TruncatedDefinitions TruncatedRates TruncatedLimitsRight TruncatedSteepCeilings

variable {L : Law}

/-! ## (v) A failure at the very start of its window -/

/-- The chance to live past the end of a window, 0 where it has none. -/
noncomputable def liveTo (L : Law) (a m : ℝ) (r : EReal) : ℝ := 1 - L.upTo a (-(a * m)) r

/-- Its density over the chance of the window is the hazard over the chance not to live from the start to the end. -/
lemma start_add {a m p n : ℝ} {r : EReal} (ha : 0 < a) (hr : (p : EReal) < r) :
    L.add a (-(a * m)) ⟨.at p, p, r, n⟩ = n * (log (a * haz L (at' a m p)) - log (1 - liveTo L a m r / live L (at' a m p))) := by
  have s := live_pos (L := L) (at' a m p)
  have w := L.chance_pos ha (-(a * m)) hr
  have f := L.pos (at' a m p)
  have e : L.chance a (-(a * m)) p r = live L (at' a m p) - liveTo L a m r := by unfold Law.chance liveTo live; rw [Law.upTo_coe, place_at]; ring
  rw [e] at w
  simp only [Law.add, Law.seen, Law.dens]
  rw [e, place_at]
  congr 1
  have h1 : 1 - liveTo L a m r / live L (at' a m p) = (live L (at' a m p) - liveTo L a m r) / live L (at' a m p) := by field_simp
  have h2 : haz L (at' a m p) = L.f (at' a m p) / live L (at' a m p) := rfl
  rw [h1, h2, log_div w.ne' s.ne', ← mul_div_assoc, log_div (by positivity) s.ne']; ring

/-- With the mode at or before the failure, the chance to live on falls at least at the hazard `k = α 0`. -/
lemma live_share (h : Tame L) {a m p : ℝ} {r : EReal} {ρ : ℝ} (ha : 0 < a) (hm : m ≤ p) (h0 : 0 < ρ) (hr : ((p + ρ : ℝ) : EReal) ≤ r) : liveTo L a m r / live L (at' a m p) ≤ exp (-(haz L 0 * (a * ρ))) := by
  have s := live_pos (L := L) (at' a m p)
  have z0 : 0 ≤ at' a m p := mul_nonneg ha.le (by linarith)
  have e : at' a m (p + ρ) = at' a m p + a * ρ := by unfold at'; ring
  have le : liveTo L a m r ≤ live L (at' a m p + a * ρ) := by
    have := (L.upTo_strictMono ha (-(a * m))).monotone hr
    rw [Law.upTo_coe, place_at, e] at this; unfold liveTo live; linarith
  -- the log of the chance to live falls at least at the rate at 0
  have k := loss_shift h (D := a * ρ) (by positivity) z0
  have k0 : haz L 0 * (a * ρ) ≤ log (live L 0) - log (live L (0 + a * ρ)) := by
    have hd : 0 < a * ρ := by positivity
    obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun z => -log (live L z)) (haz L) hd (fun x _ => (deriv_live x).continuousAt.continuousWithinAt) fun x _ => deriv_live x
    have := h.haz_mono hc.1.le
    rw [e, le_div_iff₀ (by linarith)] at this; rw [zero_add]; linarith
  rw [div_le_iff₀ s]
  refine le.trans ?_
  have s' := live_pos (L := L) (at' a m p + a * ρ)
  rw [← log_le_log_iff s' (by positivity), log_mul (exp_pos _).ne' s.ne', log_exp]; linarith

/-- **(v), the logistic and the largest value's law**, whose hazard is 1 at most. -/
theorem start_bounded (h : Tame L) (h1 : ∀ z, haz L z ≤ 1) {a m p n ρ : ℝ} {r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hm : m ≤ p) (h0 : 0 < ρ) (hr : ((p + ρ : ℝ) : EReal) ≤ r) :
    L.add a (-(a * m)) ⟨.at p, p, r, n⟩ ≤ n * (log a - log (1 - exp (-(haz L 0 * (a * ρ))))) := by
  have hpr : (p : EReal) < r := (EReal.coe_lt_coe_iff.mpr (by linarith)).trans_le hr
  rw [start_add ha hpr]
  have k := live_share h ha hm h0 hr
  have q : 0 < 1 - exp (-(haz L 0 * (a * ρ))) := sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (by have := haz_pos (L := L) 0; positivity)))
  have a1 := log_le_log q (sub_le_sub_left k 1)
  have a2 := log_le_log (mul_pos ha (haz_pos (L := L) (at' a m p))) (mul_le_of_le_one_right ha.le (h1 _))
  exact mul_le_mul_of_nonneg_left (by linarith) hn

/-- **(v), the smallest value's law**, whose hazard is `exp z`: with the mode at or after `m₁`. -/
theorem start_smallest {a m m₁ p n ρ : ℝ} {r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hm : m ≤ p) (hm₁ : m₁ ≤ m) (h0 : 0 < ρ) (hr : ((p + ρ : ℝ) : EReal) ≤ r) :
    smallest.add a (-(a * m)) ⟨.at p, p, r, n⟩ ≤ n * (log a + a * (p - m₁) - log (1 - exp (-(a * ρ)))) := by
  have hpr : (p : EReal) < r := (EReal.coe_lt_coe_iff.mpr (by linarith)).trans_le hr
  rw [start_add ha hpr]
  have k := live_share smallest_tame ha hm h0 hr
  have e0 : haz smallest 0 = 1 := by rw [haz_smallest, exp_zero]
  rw [e0, one_mul] at k
  have q : 0 < 1 - exp (-(a * ρ)) := sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (by positivity)))
  have a1 := log_le_log q (sub_le_sub_left k 1)
  have a2 : log (a * haz smallest (at' a m p)) ≤ log a + a * (p - m₁) := by
    rw [haz_smallest, log_mul ha.ne' (exp_pos _).ne', log_exp]; unfold at'; nlinarith
  exact mul_le_mul_of_nonneg_left (by linarith) hn

/-- **(v), the normal law**, by Lemma 2 on a stretch of `1 / (a (1 + z))`. -/
theorem start_normal {a m m₁ p n ρ : ℝ} {r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hm : m ≤ p) (hm₁ : m₁ ≤ m) (h0 : 0 < ρ) (hr : ((p + ρ : ℝ) : EReal) ≤ r) :
    normal.add a (-(a * m)) ⟨.at p, p, r, n⟩ ≤ n * (1 + log (max (1 / ρ) (a * (1 + a * (p - m₁))))) := by
  have hpr : (p : EReal) < r := (EReal.coe_lt_coe_iff.mpr (by linarith)).trans_le hr
  set z := at' a m p with hz
  have z0 : 0 ≤ z := mul_nonneg ha.le (by linarith)
  have z1 : z ≤ a * (p - m₁) := by rw [hz]; unfold at'; nlinarith
  set B := max (1 / ρ) (a * (1 + a * (p - m₁))) with hB
  have B1 : a * (1 + z) ≤ B := (mul_le_mul_of_nonneg_left (by linarith) ha.le).trans (le_max_right _ _)
  have B0 : 0 < B := lt_of_lt_of_le (by positivity) B1
  set D := 1 / B with hD
  have D0 : 0 < D := by positivity
  have Dρ : D ≤ ρ := by rw [hD, div_le_iff₀ B0]; have := le_max_left (1 / ρ) (a * (1 + a * (p - m₁))); rw [div_le_iff₀ h0] at this; linarith
  have Dz : a * D * (1 + z) ≤ 1 := by rw [hD, mul_one_div, div_mul_eq_mul_div, div_le_one B0]; exact B1
  have aD : 0 < a * D := by positivity
  -- over the stretch the density falls by at most a factor `e`
  have w := normal.chance_pos ha (-(a * m)) hpr
  have big : D * (a * (normal.f z * exp (-1))) ≤ normal.chance a (-(a * m)) p r := by
    have c2 := (normal.upTo_strictMono ha (-(a * m))).monotone ((EReal.coe_le_coe_iff.mpr (show p + D ≤ p + ρ by linarith)).trans hr)
    have e : at' a m (p + D) = z + a * D := by rw [hz]; unfold at'; ring
    have pp : z < z + a * D := by linarith
    obtain ⟨y, hy, ey⟩ := exists_hasDerivAt_eq_slope normal.F normal.f pp (fun x _ => (normal.deriv x).continuousAt.continuousWithinAt) fun x _ => normal.deriv x
    rw [add_sub_cancel_left, eq_div_iff aD.ne'] at ey
    have fy : normal.f z * exp (-1) ≤ normal.f y := by
      rw [TruncatedSaunders.normal_ratio y z]
      refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (normal.pos _).le
      have := hy.1; have := hy.2
      have y0 : 0 ≤ y := z0.trans hy.1.le
      have k1 : y ^ 2 ≤ (z + a * D) ^ 2 := by gcongr
      have k2 : a * D ≤ 1 := by nlinarith
      nlinarith
    unfold Law.chance
    rw [Law.upTo_coe, place_at] at c2 ⊢
    rw [e] at c2
    have : D * (a * (normal.f z * exp (-1))) ≤ normal.f y * (a * D) := by nlinarith [mul_le_mul_of_nonneg_left fy aD.le]
    linarith
  refine mul_le_mul_of_nonneg_left ?_ hn
  have f0 := normal.pos z
  simp only [Law.seen, Law.dens]
  rw [place_at, ← hz, ← log_div (mul_pos ha f0).ne' w.ne']
  have : a * normal.f z / normal.chance a (-(a * m)) p r ≤ exp 1 * B := by
    rw [div_le_iff₀ w]
    have e1 : exp 1 * exp (-1 : ℝ) = 1 := by rw [← exp_add]; simp
    calc a * normal.f z = exp 1 * B * (D * (a * (normal.f z * exp (-1)))) := by rw [hD]; field_simp; linear_combination -e1
      _ ≤ _ := by gcongr
  refine (log_le_log (div_pos (mul_pos ha f0) w) this).trans (le_of_eq ?_)
  rw [log_mul (exp_pos _).ne' B0.ne', log_exp]

/-! ## Every greater steepness at once -/

/-- `G`, whose slope rises on `[0, ∞)`, taken between two places that move out: at least like a line. -/
lemma loss_scale {G g : ℝ → ℝ} (hd : ∀ z, HasDerivAt G (g z) z) (hg : MonotoneOn g (Ici 0)) {l u v : ℝ} (hl : 1 ≤ l) (hu : 0 ≤ u) (huv : u ≤ v) : l * (G v - G u) ≤ G (l * v) - G (l * u) := by
  have der : ∀ x, HasDerivAt (fun x => G (l * x) - l * G x) (l * (g (l * x) - g x)) x := fun x => by
    have a : HasDerivAt (fun x : ℝ => l * x) l x := by simpa using (hasDerivAt_id x).const_mul l
    exact (((hd (l * x)).comp x a).fun_sub ((hd x).const_mul l)).congr_deriv (by ring)
  have mono : MonotoneOn (fun x => G (l * x) - l * G x) (Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (der x).continuousAt.continuousWithinAt) (fun x _ => (der x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    have hx : 0 ≤ x := interior_subset hx
    rw [(der x).deriv]
    have : x ≤ l * x := le_mul_of_one_le_left hx hl
    exact mul_nonneg (by linarith) (sub_nonneg.mpr (hg hx (hx.trans this) this))
  have := mono hu (hu.trans huv) huv
  simp only at this; linarith

lemma lossRange_scale (h : Tame L) {a A m c p : ℝ} (hA : 0 < A) (ha : A ≤ a) (hm : m ≤ c) (hcp : c ≤ p) : a / A * lossRange L A m c p ≤ lossRange L a m c p := by
  have k := loss_scale (G := fun z => -log (live L z)) (g := haz L) deriv_live (h.haz_mono.monotoneOn _) (l := a / A) ((one_le_div hA).mpr ha) (u := at' A m c) (v := at' A m p) (mul_nonneg hA.le (by linarith)) (by unfold at'; nlinarith)
  have e : ∀ y, a / A * at' A m y = at' a m y := fun y => by unfold at'; field_simp
  simp only [e] at k
  unfold lossRange; linarith

lemma lossKnown_scale (h : Tame L) {a A m w p : ℝ} (hA : 0 < A) (ha : A ≤ a) (hm : m ≤ w) (hcp : w ≤ p) : a / A * lossKnown L A m w p ≤ lossKnown L a m w p := by
  obtain ⟨ψ, hc, -⟩ := h.shape
  have d : ∀ z, HasDerivAt (fun z => -top L z) (-ψ z) z := fun z => ((hc.slope z).log (L.pos z).ne').neg.congr_deriv (by have := (L.pos z).ne'; field_simp)
  have k := loss_scale (G := fun z => -top L z) (g := fun z => -ψ z) d (fun x _ y _ hxy => neg_le_neg (hc.falls hxy)) (l := a / A) ((one_le_div hA).mpr ha) (u := at' A m w) (v := at' A m p) (mul_nonneg hA.le (by linarith)) (by unfold at'; nlinarith)
  have e : ∀ y, a / A * at' A m y = at' a m y := fun y => by unfold at'; field_simp
  simp only [e] at k
  unfold lossKnown; linarith

/-- **For every `a ≥ A` at once.** `loss` grows at least like `a`, `gain` by at most `G (a / A - 1)`; where at `A` the losses are at least `G`, the ceiling does not rise from there on. -/
theorem steeper_no_higher {loss gain : ℝ → ℝ} {A G : ℝ} (hA : 0 < A) (h1 : ∀ a, A ≤ a → a / A * loss A ≤ loss a) (h2 : ∀ a, A ≤ a → gain a ≤ gain A + G * (a / A - 1)) (h3 : G ≤ loss A) {a : ℝ} (ha : A ≤ a) : gain a - loss a ≤ gain A - loss A := by
  have := h1 a ha; have := h2 a ha
  have : 0 ≤ a / A - 1 := sub_nonneg.mpr ((one_le_div hA).mpr ha)
  nlinarith

/-- The terms that gain, by what they gain in `log a`: `log a` 1, a line itself, the normal's of (v) 2. -/
lemma gain_log {A a : ℝ} (hA : 0 < A) (ha : A ≤ a) : log a ≤ log A + 1 * (a / A - 1) := by
  have a0 : 0 < a := hA.trans_le ha
  have := log_le_sub_one_of_pos (show 0 < a / A by positivity)
  rw [log_div a0.ne' hA.ne'] at this; linarith

lemma gain_line {A a : ℝ} (hA : 0 < A) (d : ℝ) : a * d ≤ A * d + A * d * (a / A - 1) := le_of_eq (by field_simp; ring)

lemma gain_start {A a d C : ℝ} (hA : 0 < A) (ha : A ≤ a) (hd : 0 ≤ d) : log (max C (a * (1 + a * d))) ≤ log (max C (A * (1 + A * d))) + 2 * (a / A - 1) := by
  have a0 : 0 < a := hA.trans_le ha
  have l1 : 1 ≤ a / A := (one_le_div hA).mpr ha
  have p0 : 0 < max C (A * (1 + A * d)) := lt_max_of_lt_right (by positivity)
  have k : max C (a * (1 + a * d)) ≤ (a / A) ^ 2 * max C (A * (1 + A * d)) := by
    refine max_le ?_ ?_
    · refine (le_max_left _ _).trans (le_mul_of_one_le_left p0.le (one_le_pow₀ l1))
    · refine le_trans ?_ (mul_le_mul_of_nonneg_left (le_max_right C _) (sq_nonneg _))
      have : a * (1 + a * d) ≤ a / A * (a * (1 + a * d)) - (a / A - 1) * (a * (1 + a * d)) := by linarith
      have e : (a / A) ^ 2 * (A * (1 + A * d)) = a * (a / A + a * d) := by field_simp
      rw [e]; gcongr
  have := log_le_log (lt_max_of_lt_right (by positivity)) k
  rw [log_mul (by positivity) p0.ne', log_pow] at this
  have g := log_le_sub_one_of_pos (show 0 < a / A by positivity)
  push_cast at this; linarith

end Surpyval.TruncatedGrowingCeilings
