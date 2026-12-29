import SurpyvalProofs.TruncatedGrowingCeilings

/-!
# The tail beyond `h = H`, rows without a start, and ranges that touch

For **Theorem 12** of `docs/proofs/truncated.rst`. All ages are from 0 on. `h = a b` for the normal law and `h = a exp b` for the smallest value's: the hazard of the age is at least `h` at every age (`rate_normal`, `rate_smallest`).

* `no_start_*`: a row whose window has no start, where `b ≥ Z`;
* `tail_range`, `tail_known_normal`, `tail_known_smallest`, `tail_start_normal`, `tail_start_smallest`: the page's ceilings beyond `h = H`, and `further_no_higher`: where the terms that fall outweigh those that rise at `h = H`, the ceiling does not rise beyond;
* `touch_ceiling`, `touch_falls`: ranges that touch at `c`, seen from both sides.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedFarTail

open TruncatedDefinitions TruncatedRates TruncatedLimitsRight TruncatedSteepCeilings TruncatedGrowingCeilings

variable {L : Law}

/-- The mode of the member `(a, b)`. -/
lemma mode_place {a : ℝ} (ha : 0 < a) (b : ℝ) : -(a * (-b / a)) = b := by field_simp

lemma at_mode {a : ℝ} (ha : 0 < a) (b y : ℝ) : at' a (-b / a) y = a * y + b := by unfold at'; field_simp; ring

/-! ## Rows whose window has no start -/

/-- The unit was still running after `p`. -/
theorem no_start_running {a b Z p n : ℝ} {r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hb : Z ≤ b) (hp : 0 ≤ p) (hr : (p : EReal) < r) : L.add a b ⟨.within p r, ⊥, r, n⟩ ≤ n * log ((1 - L.F Z) / L.F Z) := by
  have w := L.chance_pos ha b (show (⊥ : EReal) < r from bot_le.trans_lt hr)
  have s := L.chance_pos ha b hr
  have FZ := L.F_pos Z
  have GZ : 0 < 1 - L.F Z := sub_pos.mpr (L.F_lt_one Z)
  refine mul_le_mul_of_nonneg_left ?_ hn
  simp only [Law.seen]
  rw [← log_div s.ne' w.ne']
  refine log_le_log (div_pos s w) ?_
  have le : L.F Z ≤ L.upTo a b p := by rw [Law.upTo_coe]; exact L.mono.monotone (by nlinarith [mul_nonneg ha.le hp])
  have r1 := L.upTo_le_one a b r
  unfold Law.chance at w s ⊢
  rw [Law.upTo_bot, sub_zero] at w ⊢
  have : (L.upTo a b r - L.upTo a b p) / L.upTo a b r ≤ 1 - L.F Z := by rw [div_le_iff₀ w]; nlinarith
  refine this.trans ?_
  rw [le_div_iff₀ FZ]; nlinarith [L.F_lt_one Z]

/-- It failed between `p` and `q`: no more than if it was still running after `p`. -/
theorem no_start_between {a b Z p q n : ℝ} {r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hb : Z ≤ b) (hp : 0 ≤ p) (hpq : p < q) (hr : (q : EReal) ≤ r) : L.add a b ⟨.within p q, ⊥, r, n⟩ ≤ n * log ((1 - L.F Z) / L.F Z) := by
  have hpq' := EReal.coe_lt_coe_iff.mpr hpq
  refine le_trans (mul_le_mul_of_nonneg_left (sub_le_sub_right ?_ _) hn) (no_start_running hn ha hb hp (hpq'.trans_le hr))
  exact log_le_log (L.chance_pos ha b hpq') (L.chance_mono ha b le_rfl hr)

/-- It failed at the known time `y`. -/
theorem no_start_known (h : Tame L) {a A b Z y n : ℝ} {r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hA : a ≤ A) (hZ : 0 ≤ Z) (hb : Z ≤ b) (hy : 0 ≤ y) (hr : (y : EReal) ≤ r) : L.add a b ⟨.at y, ⊥, r, n⟩ ≤ n * log (A * L.f Z / L.F Z) := by
  have w := L.chance_pos ha b (show (⊥ : EReal) < r from (EReal.bot_lt_coe y).trans_le hr)
  have s := L.dens_pos ha b y
  have FZ := L.F_pos Z
  have z : Z ≤ a * y + b := by nlinarith [mul_nonneg ha.le hy]
  refine mul_le_mul_of_nonneg_left ?_ hn
  simp only [Law.seen]
  rw [← log_div s.ne' w.ne']
  refine log_le_log (div_pos s w) ?_
  have le : L.F Z ≤ L.chance a b ⊥ r := by
    have := (L.upTo_strictMono ha b).monotone hr
    rw [Law.upTo_coe] at this
    unfold Law.chance; rw [Law.upTo_bot, sub_zero]; exact (L.mono.monotone z).trans this
  have f : L.f (a * y + b) ≤ L.f Z := by
    have := (top_facts h).2 Z (a * y + b) hZ z
    exact (log_le_log_iff (L.pos _) (L.pos _)).mp this
  have := L.pos Z; have := L.pos (a * y + b)
  exact div_le_div₀ (mul_nonneg (ha.le.trans hA) (L.pos _).le) (mul_le_mul hA f (L.pos _).le (ha.le.trans hA)) FZ le

/-- It was found failed: at most 0, as any range. -/
theorem no_start_failed {a b q n : ℝ} {r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hr : (q : EReal) ≤ r) : L.add a b ⟨.within ⊥ q, ⊥, r, n⟩ ≤ 0 := by
  have s := L.chance_pos ha b (EReal.bot_lt_coe q)
  have := log_le_log s (L.chance_mono ha b le_rfl hr)
  exact mul_nonpos_of_nonneg_of_nonpos hn (by simp only [Law.seen]; linarith)

/-! ## Beyond `h = H` -/

lemma rate_normal {a b y : ℝ} (ha : 0 < a) (hy : 0 ≤ y) : a * b ≤ a * haz normal (a * y + b) := by
  rw [haz_normal]
  exact mul_le_mul_of_nonneg_left ((show b ≤ a * y + b by nlinarith [mul_nonneg ha.le hy]).trans (lt_hazN _).le) ha.le

lemma rate_smallest {a b y : ℝ} (ha : 0 < a) (hy : 0 ≤ y) : a * exp b ≤ a * haz smallest (a * y + b) := by
  rw [haz_smallest]
  exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by nlinarith [mul_nonneg ha.le hy])) ha.le

/-- What is lost from `l` to `p` where the hazard of the age is at least `h`. -/
lemma loss_rate {a b l p h : ℝ} (ha : 0 < a) (hlp : l ≤ p) (hh : ∀ y, l ≤ y → h ≤ a * haz L (a * y + b)) : h * (p - l) ≤ lossRange L a (-b / a) l p := by
  have d : ∀ y, HasDerivAt (fun y => -log (live L (a * y + b)) - h * y) (a * haz L (a * y + b) - h) y := fun y => by
    have k : HasDerivAt (fun y : ℝ => a * y + b) a y := by simpa using ((hasDerivAt_id y).const_mul a).add_const b
    have k2 : HasDerivAt (fun y => -log (live L (a * y + b))) (haz L (a * y + b) * a) y := HasDerivAt.comp (h₂ := fun z => -log (live L z)) (h := fun y => a * y + b) y (deriv_live _) k
    exact (k2.fun_sub ((hasDerivAt_id y).const_mul h)).congr_deriv (by ring)
  have m : MonotoneOn (fun y => -log (live L (a * y + b)) - h * y) (Ici l) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici l) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(d x).deriv]; linarith [hh x (interior_subset hx)]
  have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr hlp) hlp
  simp only at this
  unfold lossRange; rw [at_mode ha, at_mode ha]; linarith

/-- **A range that starts inside its window** has at most `-h (p - l)`. -/
theorem tail_range (h : Tame L) {a b l p n g : ℝ} {r q : EReal} (hL : Fair ⟨.within p q, l, r, n⟩) (ha : 0 < a) (hb : 0 ≤ b) (hl : 0 ≤ l) (hlp : l ≤ p) (hg : ∀ y, l ≤ y → g ≤ a * haz L (a * y + b)) :
    L.add a b ⟨.within p q, l, r, n⟩ ≤ n * -(g * (p - l)) := by
  have m : -b / a ≤ l := (div_nonpos_of_nonpos_of_nonneg (by linarith) ha.le).trans hl
  have k := steep_range h hL (a := a) (m := -b / a) (m₂ := -b / a) (c := l) (p := p) ha le_rfl (by simp) rfl le_rfl hlp
  rw [mode_place ha] at k
  exact k.trans (mul_le_mul_of_nonneg_left (neg_le_neg (loss_rate ha hlp hg)) hL.weight.le)

/-- **An exact failure**, the normal law: at most `log (2 / (p - l)) - h (p - l) / 2`. -/
theorem tail_known_normal {a b l p n : ℝ} {r : EReal} (hL : Fair ⟨.at p, l, r, n⟩) (ha : 0 < a) (hb : 0 ≤ b) (hl : 0 ≤ l) (hlp : l < p) :
    normal.add a b ⟨.at p, l, r, n⟩ ≤ n * (log (2 / (p - l)) - a * b * (p - l) / 2) := by
  have m : -b / a ≤ l := (div_nonpos_of_nonpos_of_nonneg (by linarith) ha.le).trans hl
  have k := steep_known normal_tame hL (a := a) (m := -b / a) (m₂ := -b / a) (c := l) (p := p) ha le_rfl le_rfl m hlp
  rw [mode_place ha] at k
  refine k.trans (mul_le_mul_of_nonneg_left (sub_le_sub_left ?_ _) hL.weight.le)
  have e : ∀ x y : ℝ, top normal x - top normal y = (y ^ 2 - x ^ 2) / 2 := fun x y => by
    unfold top; rw [TruncatedSaunders.normal_ratio x y, log_mul (normal.pos _).ne' (exp_pos _).ne', log_exp]; ring
  unfold lossKnown; rw [e, at_mode ha, at_mode ha]
  have : ((a * p + b) ^ 2 - (a * ((l + p) / 2) + b) ^ 2) / 2 = a * b * (p - l) / 2 + a ^ 2 * (p - l) / 4 * (p + (l + p) / 2) := by ring
  rw [this]
  have : 0 ≤ a ^ 2 * (p - l) / 4 * (p + (l + p) / 2) := by have := sub_pos.mpr hlp; have : 0 ≤ p := hl.trans hlp.le; positivity
  linarith

/-- `k eᵗ / (exp (k D (eᵗ - 1) / t) - 1) ≤ k / (exp (k D) - 1)` where `k D ≥ 2`. -/
lemma smaller_share {k D t : ℝ} (ht : 0 < t) (h2 : 2 ≤ k * D) : exp t * (exp (k * D) - 1) ≤ exp (k * D * (exp t - 1) / t) - 1 := by
  have q := quadratic_le_exp_of_nonneg ht.le
  have a : k * D + t ≤ k * D * (exp t - 1) / t := by
    rw [le_div_iff₀ ht]
    have : t + t ^ 2 / 2 ≤ exp t - 1 := by linarith
    nlinarith [mul_le_mul_of_nonneg_left this (by linarith : 0 ≤ k * D), mul_nonneg (sub_nonneg.mpr h2) (sq_nonneg t)]
  have b := exp_le_exp.mpr a
  rw [exp_add] at b
  have : 1 ≤ exp t := one_le_exp ht.le
  nlinarith

/-- `x / (exp (x D) - 1)` falls. -/
lemma share_falls {x y D : ℝ} (hx : 0 < x) (hxy : x ≤ y) (hD : 0 < D) : y / (exp (y * D) - 1) ≤ x / (exp (x * D) - 1) := by
  have a : 0 < exp (x * D) - 1 := by have := add_one_lt_exp (by positivity : x * D ≠ 0); have := mul_pos hx hD; linarith
  have b : 0 < exp (y * D) - 1 := by have : exp (x * D) ≤ exp (y * D) := exp_le_exp.mpr (by gcongr); linarith
  rw [div_le_div_iff₀ b a]
  -- the chord of the exponential from 0 on gets steeper
  have y0 := hx.trans_le hxy
  have c := convexOn_exp.2 (mem_univ 0) (mem_univ (y * D)) (show 0 ≤ 1 - x / y by rw [sub_nonneg, div_le_one y0]; exact hxy) (show 0 ≤ x / y by positivity) (by ring)
  have e : (1 - x / y) • (0 : ℝ) + (x / y) • (y * D) = x * D := by simp only [smul_eq_mul]; field_simp; ring
  rw [e] at c
  simp only [smul_eq_mul, exp_zero, mul_one] at c
  have := mul_le_mul_of_nonneg_left c y0.le
  have e2 : y * (1 - x / y + x / y * exp (y * D)) = y + x * (exp (y * D) - 1) := by field_simp; ring
  rw [e2] at this; linarith

/-- **An exact failure**, the smallest value's law: at most `log (h / (exp (h (p - l)) - 1))`, where `h (p - l) ≥ 2`. -/
theorem tail_known_smallest {a b l p n : ℝ} {r : EReal} (hL : Fair ⟨.at p, l, r, n⟩) (ha : 0 < a) (hl : 0 ≤ l) (hlp : l < p) (h2 : 2 ≤ a * exp b * (p - l)) :
    smallest.add a b ⟨.at p, l, r, n⟩ ≤ n * log (a * exp b / (exp (a * exp b * (p - l)) - 1)) := by
  set h := a * exp b with hh
  have h0 : 0 < h := by positivity
  have D0 : 0 < p - l := sub_pos.mpr hlp
  have hr : (p : EReal) ≤ r := hL.last
  have w := smallest.chance_pos ha b hL.window
  have s := smallest.dens_pos ha b p
  refine mul_le_mul_of_nonneg_left ?_ hL.weight.le
  simp only [Law.seen]
  rw [← log_div s.ne' w.ne']
  refine log_le_log (div_pos s w) ?_
  have w' := smallest.chance_pos ha b (EReal.coe_lt_coe_iff.mpr hlp)
  refine (div_le_div_of_nonneg_left s.le w' (smallest.chance_mono ha b le_rfl hr)).trans ?_
  set k := h * exp (a * l) with hk
  set t := a * (p - l) with ht
  have t0 : 0 < t := by positivity
  have hkh : h ≤ k := le_mul_of_one_le_right h0.le (one_le_exp (by positivity))
  have k0 : 0 < k := h0.trans_le hkh
  have k2 : 2 ≤ k * (p - l) := h2.trans (by gcongr)
  -- the density over the chance of the stretch from `l` to `p`
  have ez : exp (a * l + b) = k / a := by rw [hk, hh, exp_add]; field_simp
  have ep : exp (a * p + b) = k / a * exp t := by rw [← ez, ← exp_add]; congr 1; rw [ht]; ring
  have eq : smallest.dens a b p / smallest.chance a b l p = k * exp t / (exp (k * (p - l) * (exp t - 1) / t) - 1) := by
    have e1 : smallest.dens a b p = k * exp t * exp (-(k / a * exp t)) := by simp only [Law.dens, smallest]; rw [ep]; field_simp
    have e2 : smallest.chance a b l p = exp (-(k / a * exp t)) * (exp (k * (p - l) * (exp t - 1) / t) - 1) := by
      simp only [Law.chance, Law.upTo_coe, smallest]
      rw [ep, ez, mul_sub, ← exp_add, mul_one, show -(k / a * exp t) + k * (p - l) * (exp t - 1) / t = -(k / a) by rw [ht]; field_simp; ring]; ring
    rw [e1, e2, mul_comm (exp (-(k / a * exp t))), mul_div_mul_right _ _ (exp_pos _).ne']
  rw [eq]
  refine le_trans ?_ (share_falls h0 hkh D0)
  have q := smaller_share t0 k2
  have p1 : 0 < exp (k * (p - l)) - 1 := by have := add_one_lt_exp (by positivity : k * (p - l) ≠ 0); linarith
  have p2 : 0 < exp (k * (p - l) * (exp t - 1) / t) - 1 := lt_of_lt_of_le (by positivity) q
  rw [div_le_div_iff₀ p2 p1]; nlinarith [mul_le_mul_of_nonneg_left q k0.le]

/-- **A failure at the start of its own window**, the smallest value's law. -/
theorem tail_start_smallest {a b p n ρ : ℝ} {r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hp : 0 ≤ p) (h0 : 0 < ρ) (hr : ((p + ρ : ℝ) : EReal) ≤ r) :
    smallest.add a b ⟨.at p, p, r, n⟩ ≤ n * (log (a * exp b) + a * p - log (1 - exp (-(a * exp b * ρ)))) := by
  have hpr : (p : EReal) < r := (EReal.coe_lt_coe_iff.mpr (by linarith)).trans_le hr
  have e := start_add (L := smallest) (m := -b / a) (n := n) ha hpr
  rw [mode_place ha, at_mode ha] at e
  rw [e]
  have s := live_pos (L := smallest) (a * p + b)
  have s' := live_pos (L := smallest) (a * (p + ρ) + b)
  have k : liveTo smallest a (-b / a) r / live smallest (a * p + b) ≤ exp (-(a * exp b * ρ)) := by
    have le : liveTo smallest a (-b / a) r ≤ live smallest (a * (p + ρ) + b) := by
      have := (smallest.upTo_strictMono ha b).monotone hr
      rw [Law.upTo_coe] at this; unfold liveTo live; rw [mode_place ha]; linarith
    rw [div_le_iff₀ s]
    refine le.trans ?_
    have := loss_rate (L := smallest) (a := a) (b := b) (l := p) (p := p + ρ) ha (by linarith) fun y hy => rate_smallest ha (hp.trans hy)
    unfold lossRange at this
    rw [at_mode ha, at_mode ha, add_sub_cancel_left] at this
    rw [← log_le_log_iff s' (by positivity), log_mul (exp_pos _).ne' s.ne', log_exp]; linarith
  have q : 0 < 1 - exp (-(a * exp b * ρ)) := sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (by positivity)))
  have a1 := log_le_log q (sub_le_sub_left k 1)
  have a2 : log (a * haz smallest (a * p + b)) = log (a * exp b) + a * p := by
    rw [haz_smallest, exp_add, ← mul_assoc, mul_right_comm, log_mul (by positivity) (exp_pos _).ne', log_exp]
  rw [a2]
  exact mul_le_mul_of_nonneg_left (by linarith) hn

/-- And the normal law, for `b ≥ Z`, `k = a²`. -/
theorem tail_start_normal {a b Z p n ρ : ℝ} {r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hZ : 0 < Z) (hb : Z ≤ b) (hp : 0 ≤ p) (h0 : 0 < ρ) (hr : ((p + ρ : ℝ) : EReal) ≤ r) :
    normal.add a b ⟨.at p, p, r, n⟩ ≤ n * (1 + log (max (1 / ρ) ((a * b + a ^ 2 * p) * (1 + 1 / Z)))) := by
  have m : -b / a ≤ p := (div_nonpos_of_nonpos_of_nonneg (by linarith) ha.le).trans hp
  have k := start_normal (m := -b / a) (m₁ := -b / a) hn ha m le_rfl h0 hr
  rw [mode_place ha] at k
  refine k.trans (mul_le_mul_of_nonneg_left ?_ hn)
  have e : a * (1 + a * (p - -b / a)) = a + (a * b + a ^ 2 * p) := by field_simp; ring
  rw [e]
  refine add_le_add_right (log_le_log (lt_max_of_lt_left (by positivity)) (max_le_max_left _ ?_)) 1
  have : a ≤ (a * b + a ^ 2 * p) * (1 / Z) := by
    rw [mul_one_div, le_div_iff₀ hZ]
    have := mul_le_mul_of_nonneg_left hb ha.le
    have : 0 ≤ a ^ 2 * p := by positivity
    linarith
  linarith

/-! ### No higher beyond -/

/-- **The two sums at `h = H`.** The terms that rise do so by at most `G` for every `h / H - 1`, those that fall by at least `F`; where `F ≥ G` the ceiling at `H` is one for every `h ≥ H`. -/
theorem further_no_higher {rise fall : ℝ → ℝ} {H G F : ℝ} (hH : 0 < H) (h1 : ∀ h, H ≤ h → rise h ≤ rise H + G * (h / H - 1)) (h2 : ∀ h, H ≤ h → fall h ≤ fall H - F * (h / H - 1)) (h3 : G ≤ F) {h : ℝ} (hh : H ≤ h) :
    rise h + fall h ≤ rise H + fall H := by
  have := h1 h hh; have := h2 h hh
  nlinarith [sub_nonneg.mpr ((one_le_div hH).mpr hh)]

/-- `-h D` falls by `H D`, the exact failure's terms by at least that or half of it, and that of a start of a window does not rise. -/
lemma fall_line {H h D : ℝ} (hH : 0 < H) : -(h * D) = -(H * D) - H * D * (h / H - 1) := by field_simp; ring

lemma fall_share {H h D : ℝ} (hH : 0 < H) (hh : H ≤ h) (hD : 0 < D) : -log (exp (h * D) - 1) ≤ -log (exp (H * D) - 1) - H * D * (h / H - 1) := by
  have a : 0 < exp (H * D) - 1 := by have := add_one_lt_exp (by positivity : H * D ≠ 0); have := mul_pos hH hD; linarith
  have e : H * D * (h / H - 1) = (h - H) * D := by field_simp
  have k : exp ((h - H) * D) * (exp (H * D) - 1) ≤ exp (h * D) - 1 := by
    have : exp (h * D) = exp ((h - H) * D) * exp (H * D) := by rw [← exp_add]; congr 1; ring
    have o : 1 ≤ exp ((h - H) * D) := one_le_exp (mul_nonneg (sub_nonneg.mpr hh) hD.le)
    rw [this]; linarith
  have := log_le_log (by positivity) k
  rw [log_mul (exp_pos _).ne' a.ne', log_exp] at this
  rw [e]; linarith

lemma fall_start {H h ρ : ℝ} (hH : 0 < H) (hh : H ≤ h) (hρ : 0 < ρ) : -log (1 - exp (-(h * ρ))) ≤ -log (1 - exp (-(H * ρ))) := by
  have q : 0 < 1 - exp (-(H * ρ)) := sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (by positivity)))
  exact neg_le_neg (log_le_log q (sub_le_sub_left (exp_le_exp.mpr (neg_le_neg (by gcongr))) 1))

/-- `a l`, where `a` is at most `A` and at most `h exp (-Z)`. -/
lemma rise_scale {H h A E l : ℝ} (hH : 0 < H) (hh : H ≤ h) (hE : 0 ≤ E) (hl : 0 ≤ l) : min A (h * E) * l ≤ min A (H * E) * l + H * E * l * (h / H - 1) := by
  have e : H * E * l * (h / H - 1) = (h * E - H * E) * l := by field_simp
  rw [e, ← add_mul]
  refine mul_le_mul_of_nonneg_right ?_ hl
  have : H * E ≤ h * E := mul_le_mul_of_nonneg_right hh hE
  rcases le_total A (H * E) with h1 | h1
  · rw [min_eq_left h1]; linarith [min_le_left A (h * E)]
  · rw [min_eq_right h1]; linarith [min_le_right A (h * E)]

/-- The normal's start of a window, with `a² ≤ min (A², (h / Z)²)`: twice. -/
lemma rise_start {H h A Z p C q : ℝ} (hH : 0 < H) (hh : H ≤ h) (hZ : 0 < Z) (hp : 0 ≤ p) (hq : 0 < q) : log (max C ((h + min (A ^ 2) ((h / Z) ^ 2) * p) * q)) ≤ log (max C ((H + min (A ^ 2) ((H / Z) ^ 2) * p) * q)) + 2 * (h / H - 1) := by
  have l1 : 1 ≤ h / H := (one_le_div hH).mpr hh
  have h0 := hH.trans_le hh
  have mH : 0 ≤ min (A ^ 2) ((H / Z) ^ 2) := le_min (sq_nonneg _) (sq_nonneg _)
  have mh : 0 ≤ min (A ^ 2) ((h / Z) ^ 2) := le_min (sq_nonneg _) (sq_nonneg _)
  have p0 : 0 < max C ((H + min (A ^ 2) ((H / Z) ^ 2) * p) * q) := lt_max_of_lt_right (by positivity)
  have sq1 : 1 ≤ (h / H) ^ 2 := one_le_pow₀ l1
  have k : max C ((h + min (A ^ 2) ((h / Z) ^ 2) * p) * q) ≤ (h / H) ^ 2 * max C ((H + min (A ^ 2) ((H / Z) ^ 2) * p) * q) := by
    refine max_le ((le_max_left _ _).trans (le_mul_of_one_le_left p0.le sq1)) ?_
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (le_max_right C _) (sq_nonneg _))
    have a : h ≤ (h / H) ^ 2 * H := by
      have : (h / H) ^ 2 * H = h * (h / H) := by field_simp
      rw [this]; exact le_mul_of_one_le_right h0.le l1
    have b : min (A ^ 2) ((h / Z) ^ 2) ≤ (h / H) ^ 2 * min (A ^ 2) ((H / Z) ^ 2) := by
      rw [mul_min_of_nonneg _ _ (sq_nonneg _)]
      refine min_le_min (le_mul_of_one_le_left (sq_nonneg _) sq1) (le_of_eq ?_)
      field_simp
    have := mul_le_mul_of_nonneg_right b hp
    calc _ ≤ ((h / H) ^ 2 * H + (h / H) ^ 2 * min (A ^ 2) ((H / Z) ^ 2) * p) * q := by gcongr
      _ = _ := by ring
  have := log_le_log (lt_max_of_lt_right (by positivity)) k
  rw [log_mul (by positivity) p0.ne', log_pow] at this
  have g := log_le_sub_one_of_pos (show 0 < h / H by positivity)
  push_cast at this; linarith

/-! ## Ranges that touch at `c` -/

/-- What a member puts beyond the ends of a window. -/
noncomputable def outside (L : Law) (a b : ℝ) (l r : EReal) : ℝ := L.upTo a b l + (1 - L.upTo a b r)

/-- **Ranges that touch at `c`**, with `s = a c + b`: a row whose range ends at `c` has at most `log Φ(s)`, one whose range starts there at most `log (1 - Φ(s))`, less `log (1 - x)`, `x` the chance outside of its window. -/
theorem touch_ceiling {a b c n : ℝ} {p q l r : EReal} (hn : 0 ≤ n) (ha : 0 < a) (hlr : l < r) :
    (p < c → L.add a b ⟨.within p c, l, r, n⟩ ≤ n * (log (L.F (a * c + b)) - log (1 - outside L a b l r))) ∧
      ((c : EReal) < q → L.add a b ⟨.within c q, l, r, n⟩ ≤ n * (log (1 - L.F (a * c + b)) - log (1 - outside L a b l r))) := by
  have e : 1 - outside L a b l r = L.chance a b l r := by unfold outside Law.chance; ring
  rw [e]
  constructor <;> intro h <;> refine mul_le_mul_of_nonneg_left (sub_le_sub_right (log_le_log (L.chance_pos ha b h) ?_) _) hn <;> unfold Law.chance <;> rw [Law.upTo_coe]
  · linarith [L.upTo_nonneg a b p]
  · linarith [L.upTo_le_one a b q]

/-- As `a` grows with `s` held, what is outside falls. So a bound at one `a` holds for all larger. -/
theorem touch_falls {a a' s c : ℝ} {l r : EReal} (ha : a ≤ a') (hl : l ≤ c) (hr : (c : EReal) ≤ r) : outside L a' (s - a' * c) l r ≤ outside L a (s - a * c) l r := by
  have h1 : L.upTo a' (s - a' * c) l ≤ L.upTo a (s - a * c) l := by
    induction l with
    | bot => simp
    | top => exact absurd hl (by simp)
    | coe l => have := EReal.coe_le_coe_iff.mp hl; rw [Law.upTo_coe, Law.upTo_coe]; exact L.mono.monotone (by nlinarith)
  have h2 : L.upTo a (s - a * c) r ≤ L.upTo a' (s - a' * c) r := by
    induction r with
    | bot => exact absurd hr (by simp)
    | top => simp
    | coe r => have := EReal.coe_le_coe_iff.mp hr; rw [Law.upTo_coe, Law.upTo_coe]; exact L.mono.monotone (by nlinarith)
  unfold outside; linarith

end Surpyval.TruncatedFarTail

#print axioms Surpyval.TruncatedFarTail.no_start_running
#print axioms Surpyval.TruncatedFarTail.no_start_between
#print axioms Surpyval.TruncatedFarTail.no_start_known
#print axioms Surpyval.TruncatedFarTail.tail_range
#print axioms Surpyval.TruncatedFarTail.tail_known_normal
#print axioms Surpyval.TruncatedFarTail.tail_known_smallest
#print axioms Surpyval.TruncatedFarTail.tail_start_smallest
#print axioms Surpyval.TruncatedFarTail.tail_start_normal
#print axioms Surpyval.TruncatedFarTail.further_no_higher
#print axioms Surpyval.TruncatedFarTail.touch_ceiling
#print axioms Surpyval.TruncatedFarTail.touch_falls
