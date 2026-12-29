import SurpyvalProofs.TruncatedGomp
import SurpyvalProofs.TruncatedTiltLimits

/-!
# The Gompertz: what one row tends to

For **Theorem 16 (a)** of `docs/proofs/truncated.rst`, along any members, by where the shape and the rate go:

* `low_*`: the shape to a number, the rate to 0. Next to no failures: the density `exp (shape * y)` inside the windows with an end, and nothing ever fails in the others;
* `high_*`: the shape to a number, the rate without end;
* `entry_*`: the shape to minus infinity: failure at entry or never.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedGompRows

open TruncatedDefinitions TruncatedMembers TruncatedGomp TruncatedLimitsCeiling TruncatedLimitsRight

variable {α : Type*} {u : Filter α} {a r : α → ℝ}

omit α in
lemma grow_nonneg (shape : ℝ) {s t : ℝ} (h : s ≤ t) : 0 ≤ grow shape s t := by
  rcases h.eq_or_lt with rfl | h
  · simp [grow]
  · exact (grow_pos shape h).le

omit α in
lemma live_split (shape rate l p q : ℝ) : live shape rate l p - live shape rate l q = live shape rate l p * (1 - exp (-(rate * grow shape p q))) := by
  simp only [live_coe]; rw [mul_sub, ← exp_add, ← grow_add shape l p q]; ring_nf

/-! ## The rate to 0 -/

section Low

variable {a0 : ℝ} (h0 : ∀ k, 0 < r k) (ha : Tendsto a u (𝓝 a0)) (hr : Tendsto r u (𝓝 0))
include ha

lemma grow_tends (s t : ℝ) : Tendsto (fun k => grow (a k) s t) u (𝓝 (grow a0 s t)) := ((grow_cont s t).tendsto a0).comp ha

include hr

lemma low_live (l p : ℝ) : Tendsto (fun k => live (a k) (r k) l p) u (𝓝 1) := by
  have := (continuous_exp.tendsto _).comp ((hr.mul (grow_tends ha l p)).neg)
  simpa [Function.comp_def] using this

include h0

lemma low_chance (l : ℝ) {p q : ℝ} (hpq : p ≤ q) : Tendsto (fun k => (live (a k) (r k) l p - live (a k) (r k) l q) / r k) u (𝓝 (grow a0 p q)) := by
  have g := grow_tends ha p q
  have key : Tendsto (fun k => (1 - exp (-(r k * grow (a k) p q))) / r k) u (𝓝 (grow a0 p q)) := by
    have low : Tendsto (fun k => grow (a k) p q / (1 + r k * grow (a k) p q)) u (𝓝 (grow a0 p q)) := by
      have := g.div ((hr.mul g).const_add 1) (by norm_num)
      simpa [Pi.div_def] using this
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le low g (fun k => ?_) (fun k => ?_)
    · have x0 : 0 ≤ r k * grow (a k) p q := mul_nonneg (h0 k).le (grow_nonneg _ hpq)
      have h1 : exp (-(r k * grow (a k) p q)) ≤ 1 / (1 + r k * grow (a k) p q) := by
        rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (by linarith) (by linarith [add_one_le_exp (r k * grow (a k) p q)])
      have h2 : 1 / (1 + r k * grow (a k) p q) = 1 - r k * grow (a k) p q / (1 + r k * grow (a k) p q) := by field_simp; ring
      dsimp only
      rw [le_div_iff₀ (h0 k), div_mul_eq_mul_div, mul_comm (grow (a k) p q)]; linarith
    · dsimp only
      rw [div_le_iff₀ (h0 k)]
      have := add_one_le_exp (-(r k * grow (a k) p q)); linarith
  have := (low_live ha hr l p).mul key
  rw [one_mul] at this
  refine this.congr fun k => ?_
  rw [live_split]; ring

omit ha hr h0 α in
lemma gamma_mass (a0 p q : ℝ) (h : p ≤ q) : TruncatedTilt.gamma.mass (a0, 0) p q = grow a0 p q := by
  have : TruncatedTilt.stretch (p : EReal) (q : EReal) = Ioo p q := by
    ext y; exact ⟨fun h => ⟨EReal.coe_lt_coe_iff.mp h.1, EReal.coe_lt_coe_iff.mp h.2⟩, fun h => ⟨EReal.coe_lt_coe_iff.mpr h.1, EReal.coe_lt_coe_iff.mpr h.2⟩⟩
  unfold TruncatedTilt.Tilt.mass grow
  rw [this, intervalIntegral.integral_of_le h, integral_Ioc_eq_integral_Ioo]
  refine setIntegral_congr_fun measurableSet_Ioo fun y _ => ?_
  simp only [TruncatedTilt.Tilt.psi, TruncatedTilt.gamma]; congr 1; ring

/-- In a window with an end: the density `exp (a0 * y)`. -/
lemma low_tends {row : LineRow} (hL : row.Legal) {l e : ℝ} (hl : row.l = l) (he : row.r = e) : Tendsto (fun k => gompAdd (a k) (r k) row) u (𝓝 (TruncatedTilt.gamma.add (a0, 0) row)) := by
  have eq := fun k => gompAdd_eq (shape := a k) (h0 k) hL hl
  obtain ⟨seen, l', r', n⟩ := row
  obtain rfl : l' = l := hl
  obtain rfl : r' = e := he
  have hle : l < e := by
    cases seen with
    | «at» y => exact EReal.coe_lt_coe_iff.mp (hL.2.1.trans_le hL.2.2)
    | within p q => exact EReal.coe_lt_coe_iff.mp ((hL.2.1.trans_lt hL.2.2.1).trans_le hL.2.2.2)
  have w := low_chance h0 ha hr l hle.le
  have w1 : ∀ k, live (a k) (r k) l l = 1 := fun k => by simp [grow]
  simp only [w1] at w
  have wp : ∀ k, 0 < (1 - live (a k) (r k) l e) / r k := fun k => div_pos (by
    rw [sub_pos, live_coe]; exact exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos (h0 k) (grow_pos _ hle)))) (h0 k)
  have wl := w.log (grow_pos a0 hle).ne'
  simp only [eq, TruncatedTilt.Tilt.add, gamma_mass a0 l e hle.le]
  refine Tendsto.const_mul n ?_
  cases seen with
  | «at» y =>
    have s : Tendsto (fun k => log (exp (a k * y) * live (a k) (r k) l y)) u (𝓝 (log (exp (a0 * y) * 1))) :=
      (((continuous_exp.tendsto _).comp (ha.mul_const y)).mul (low_live ha hr l y)).log (by positivity)
    have := s.sub wl
    have e0 : TruncatedTilt.gamma.seen (a0, 0) (.at y) = exp (a0 * y) * 1 := by simp [TruncatedTilt.Tilt.seen, TruncatedTilt.Tilt.psi, TruncatedTilt.gamma]
    rw [e0]
    refine this.congr fun k => ?_
    have h1 : 0 < live (a k) (r k) l y := exp_pos _
    have h2 : 1 - live (a k) (r k) l e ≠ 0 := fun h => by have := wp k; rw [h, zero_div] at this; exact lt_irrefl _ this
    simp only
    rw [log_div h2 (h0 k).ne', mul_assoc, log_mul (h0 k).ne' (by positivity)]; ring
  | within p q =>
    obtain ⟨-, h1, h2, h3⟩ := hL
    have hp : p ≠ ⊤ := (h2.trans_le (h3.trans le_top)).ne
    have hp' : p ≠ ⊥ := ((EReal.bot_lt_coe l).trans_le h1).ne'
    have hq : q ≠ ⊤ := (h3.trans_lt (EReal.coe_lt_top e)).ne
    have hq' : q ≠ ⊥ := (bot_le.trans_lt h2).ne'
    lift p to ℝ using ⟨hp, hp'⟩
    lift q to ℝ using ⟨hq, hq'⟩
    have hpq := EReal.coe_lt_coe_iff.mp h2
    have s := low_chance h0 ha hr l hpq.le
    have := (s.log (grow_pos a0 hpq).ne').sub wl
    have e0 : TruncatedTilt.gamma.seen (a0, 0) (.within p q) = grow a0 p q := gamma_mass a0 p q hpq.le
    rw [e0]
    refine this.congr fun k => ?_
    have h1 : 0 < live (a k) (r k) l p - live (a k) (r k) l q := by
      rw [live_split]; exact mul_pos (exp_pos _) (sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos (h0 k) (grow_pos _ hpq)))))
    have h2 : 1 - live (a k) (r k) l e ≠ 0 := fun h => by have := wp k; rw [h, zero_div] at this; exact lt_irrefl _ this
    simp only
    rw [log_div h2 (h0 k).ne', log_div h1.ne' (h0 k).ne']; ring

/-- A unit still running in a window without an end adds nothing in the end. -/
lemma low_run {row : LineRow} (hL : row.Legal) {l : ℝ} (hl : row.l = l) (he : row.stops = ⊤) : Tendsto (fun k => gompAdd (a k) (r k) row) u (𝓝 0) := by
  have eq := fun k => gompAdd_eq (shape := a k) (h0 k) hL hl
  obtain ⟨seen, l', r', n⟩ := row
  obtain rfl : l' = l := hl
  cases seen with
  | «at» y => exact absurd he (EReal.coe_ne_top y)
  | within p q =>
    obtain rfl : q = ⊤ := he
    obtain ⟨-, h1, h2, h3⟩ := hL
    obtain rfl : r' = ⊤ := top_le_iff.mp h3
    lift p to ℝ using ⟨h2.ne, ((EReal.bot_lt_coe l).trans_le h1).ne'⟩
    simp only [eq, live_top, sub_zero, log_one]
    simpa using ((low_live ha hr l p).log one_ne_zero).const_mul n

/-- Another row there is ruled out. -/
lemma low_lost {row : LineRow} (hL : row.Legal) {l : ℝ} (hl : row.l = l) (he : row.r = ⊤) (hs : row.stops ≠ ⊤) : Tendsto (fun k => gompAdd (a k) (r k) row) u atBot := by
  have eq := fun k => gompAdd_eq (shape := a k) (h0 k) hL hl
  obtain ⟨seen, l', r', n⟩ := row
  obtain rfl : l' = l := hl
  obtain rfl : r' = ⊤ := he
  have hn : 0 < n := hL.1
  simp only [eq, live_top, sub_zero, log_one]
  refine Tendsto.const_mul_atBot hn ?_
  have low : ∀ {f : α → ℝ}, (∀ k, 0 < f k) → Tendsto f u (𝓝 0) → Tendsto (fun k => log (f k)) u atBot := fun hp hf =>
    tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨hf, .of_forall hp⟩)
  cases seen with
  | «at» y =>
    refine low (fun k => mul_pos (mul_pos (h0 k) (exp_pos _)) (exp_pos _)) ?_
    simpa using (hr.mul ((continuous_exp.tendsto _).comp (ha.mul_const y))).mul (low_live ha hr l y)
  | within p q =>
    obtain ⟨-, h1, h2, h3⟩ := hL
    lift q to ℝ using ⟨hs, (bot_le.trans_lt h2).ne'⟩
    lift p to ℝ using ⟨(h2.trans_le le_top).ne, ((EReal.bot_lt_coe l).trans_le h1).ne'⟩
    have hpq := EReal.coe_lt_coe_iff.mp h2
    refine low (fun k => by dsimp only; rw [live_split]; exact mul_pos (exp_pos _) (sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos (h0 k) (grow_pos _ hpq)))))) ?_
    simpa using (low_live ha hr l p).sub (low_live ha hr l q)

end Low

/-! ## The rate without end -/

/-- A row that starts inside its window is lost. -/
lemma high_lost {a0 : ℝ} (h0 : ∀ k, 0 < r k) (ha : Tendsto a u (𝓝 a0)) (hr : Tendsto r u atTop) {row : LineRow} (hL : row.Legal) {l p : ℝ} (hl : row.l = l) (hp : row.starts = p) (hlp : l < p) :
    Tendsto (fun k => gompAdd (a k) (r k) row) u atBot := by
  have eq := fun k => gompAdd_eq (shape := a k) (h0 k) hL hl
  have hn : 0 < row.n := hL.1
  -- the chance of the window is above 1/2 in the end
  have hm : l < (l + p) / 2 := by linarith
  have hmr : (((l + p) / 2 : ℝ) : EReal) ≤ row.r := by
    have := hL.fair.order.trans hL.fair.last
    rw [hp] at this; exact (EReal.coe_le_coe_iff.mpr (by linarith)).trans this
  have g := grow_tends ha l ((l + p) / 2)
  have big : ∀ᶠ k in u, 1 / 2 ≤ 1 - live (a k) (r k) l row.r := by
    filter_upwards [(hr.atTop_mul_pos (grow_pos a0 hm) g).eventually_ge_atTop 1] with k hk
    have h1 : live (a k) (r k) l row.r ≤ live (a k) (r k) l ((l + p) / 2 : ℝ) := by
      revert hmr; generalize row.r = e; intro hmr
      induction e with
      | bot => exact absurd hmr (by simp)
      | top => exact (exp_pos _).le
      | coe e =>
        have := EReal.coe_le_coe_iff.mp hmr
        rw [live_coe, live_coe, exp_le_exp, ← grow_add (a k) l ((l + p) / 2) e]
        have := mul_nonneg (h0 k).le (grow_nonneg (a k) this); linarith
    have h2 : live (a k) (r k) l ((l + p) / 2 : ℝ) ≤ 1 / 2 := by
      rw [live_coe, exp_neg, ← one_div]
      exact one_div_le_one_div_of_le (by norm_num) (by linarith [add_one_le_exp (r k * grow (a k) l ((l + p) / 2))])
    linarith
  -- what is left
  have lim : Tendsto (fun k => r k * (-grow (a k) l p + log (r k) / r k) + (|a k * p| + log 2)) u atBot := by
    have h1 : Tendsto (fun k => -grow (a k) l p + log (r k) / r k) u (𝓝 (-grow a0 l p + 0)) := (grow_tends ha l p).neg.add (isLittleO_log_id_atTop.tendsto_div_nhds_zero.comp hr)
    exact (hr.atTop_mul_neg (by have := grow_pos a0 hlp; linarith) h1).atBot_add ((ha.mul_const p).abs.add_const (log 2))
  refine tendsto_atBot_mono' u ?_ (Tendsto.const_mul_atBot hn lim)
  filter_upwards [big, hr.eventually_ge_atTop 1] with k k1 k2
  rw [eq]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have w : -log 2 ≤ log (1 - live (a k) (r k) l row.r) := by
    rw [← log_inv]; exact log_le_log (by norm_num) (by linarith)
  have e1 : r k * (-grow (a k) l p + log (r k) / r k) = -(r k * grow (a k) l p) + log (r k) := by have := (h0 k).ne'; field_simp
  have l0 := log_nonneg k2
  rw [e1]
  cases es : row.seen with
  | «at» y =>
    obtain rfl : y = p := by rw [LineRow.starts, es] at hp; exact EReal.coe_eq_coe_iff.mp hp
    simp only [live_coe]
    rw [log_mul (by have := h0 k; positivity) (exp_pos _).ne', log_mul (h0 k).ne' (exp_pos _).ne', log_exp, log_exp]
    have := le_abs_self (a k * y); linarith
  | within p' q =>
    obtain rfl : p' = p := by rw [LineRow.starts, es] at hp; exact hp
    have hq := hL.fair.range _ _ es
    have h1 : live (a k) (r k) l q < live (a k) (r k) l p := by
      induction q with
      | bot => exact absurd hq not_lt_bot
      | top => exact exp_pos _
      | coe q =>
        have h := EReal.coe_lt_coe_iff.mp hq
        rw [live_coe, live_coe, exp_lt_exp, ← grow_add (a k) l p q]; have := mul_pos (h0 k) (grow_pos (a k) h); linarith
    have h2 : 0 ≤ live (a k) (r k) l q := by
      induction q with
      | bot => exact zero_le_one
      | top => exact le_rfl
      | coe q => exact (exp_pos _).le
    have := log_le_log (sub_pos.mpr h1) (show live (a k) (r k) l p - live (a k) (r k) l q ≤ live (a k) (r k) l p by linarith)
    rw [live_coe, log_exp] at this
    have := abs_nonneg (a k * p)
    simp only [live_coe] at *; linarith

/-! ## The shape to minus infinity -/

/-- The integral of the hazard from the entry `l` on, without end. -/
noncomputable def whole (shape rate l : ℝ) : ℝ := rate * exp (shape * l) / -shape

omit α in
lemma whole_pos {shape rate : ℝ} (hs : shape < 0) (hr : 0 < rate) (l : ℝ) : 0 < whole shape rate l := div_pos (by positivity) (by linarith)

omit α in
lemma whole_grow {shape : ℝ} (hs : shape < 0) (rate l t : ℝ) : rate * grow shape l t = whole shape rate l * (1 - exp (shape * (t - l))) := by
  have : exp (shape * t) = exp (shape * l) * exp (shape * (t - l)) := by rw [← exp_add]; congr 1; ring
  rw [grow_eq hs.ne, whole, this]
  have := hs.ne
  field_simp; ring

omit α in
/-- What starts at `p > l` and has an end is a small part of what comes to the window: the share is at most twice `exp (shape * (p - l))`. -/
lemma entry_share {shape rate : ℝ} (hs : shape < 0) (hr : 0 < rate) {l p : ℝ} (hE : exp (shape * (p - l)) ≤ 1 / 2) {e : EReal} (hpe : (p : EReal) ≤ e) :
    whole shape rate l * exp (shape * (p - l)) * live shape rate l p ≤ 2 * exp (shape * (p - l)) * (1 - live shape rate l e) := by
  set γ := whole shape rate l with hγ
  set E := exp (shape * (p - l)) with hE'
  have g0 : 0 < γ := whole_pos hs hr l
  have E0 : 0 < E := exp_pos _
  have h1 : live shape rate l p ≤ exp (-(γ / 2)) := by
    rw [live_coe, whole_grow hs, exp_le_exp]; nlinarith
  have h2 : live shape rate l e ≤ exp (-(γ / 2)) := by
    induction e with
    | bot => exact absurd hpe (by simp)
    | top => exact (exp_pos _).le
    | coe e =>
      refine le_trans ?_ h1
      have := EReal.coe_le_coe_iff.mp hpe
      rw [live_coe, live_coe, exp_le_exp, ← grow_add shape l p e]
      have := mul_nonneg hr.le (grow_nonneg shape this); linarith
  have h3 : γ * exp (-(γ / 2)) ≤ 2 * (1 - exp (-(γ / 2))) := by
    have a := add_one_le_exp (γ / 2)
    have b := exp_pos (-(γ / 2))
    have c : exp (γ / 2) * exp (-(γ / 2)) = 1 := by rw [← exp_add]; simp
    nlinarith
  calc γ * E * live shape rate l p ≤ γ * E * exp (-(γ / 2)) := by gcongr
    _ = E * (γ * exp (-(γ / 2))) := by ring
    _ ≤ E * (2 * (1 - exp (-(γ / 2)))) := by gcongr
    _ ≤ E * (2 * (1 - live shape rate l e)) := by gcongr
    _ = _ := by ring

omit α in
lemma entry_range {shape rate : ℝ} (hs : shape < 0) (hr : 0 < rate) {l p q : ℝ} (hE : exp (shape * (p - l)) ≤ 1 / 2) {e : EReal} (hpe : (p : EReal) ≤ e) :
    live shape rate l p - live shape rate l q ≤ 2 * exp (shape * (p - l)) * (1 - live shape rate l e) := by
  refine le_trans ?_ (entry_share hs hr hE hpe)
  rw [live_split, mul_comm]
  refine mul_le_mul_of_nonneg_right ?_ (exp_pos _).le
  have h1 := add_one_le_exp (-(rate * grow shape p q))
  have h2 : rate * grow shape p q = whole shape rate l * (exp (shape * (p - l)) - exp (shape * (q - l))) := by
    have a := whole_grow hs rate l p
    have b := whole_grow hs rate l q
    rw [← grow_add shape l p q] at b; linarith
  have h3 : 0 ≤ whole shape rate l * exp (shape * (q - l)) := mul_nonneg (whole_pos hs hr l).le (exp_pos _).le
  linarith

omit α in
lemma live_lt_one {shape rate : ℝ} (hr : 0 < rate) {l : ℝ} {e : EReal} (h : (l : EReal) < e) : live shape rate l e < 1 := by
  induction e with
  | bot => exact absurd h (by simp)
  | top => exact zero_lt_one
  | coe e => rw [live_coe]; exact exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos hr (grow_pos _ (EReal.coe_lt_coe_iff.mp h))))

section Entry

variable (h0 : ∀ k, 0 < r k) (ha : Tendsto a u atBot)
include ha

lemma entry_small {l p : ℝ} (h : l < p) : Tendsto (fun k => exp (a k * (p - l))) u (𝓝 0) := tendsto_exp_atBot.comp (ha.atBot_mul_const (sub_pos.mpr h))

include h0

/-- A row that starts inside its window and has an end is lost. -/
lemma entry_lost {row : LineRow} (hL : row.Legal) {l p : ℝ} (hl : row.l = l) (hp : row.starts = p) (hlp : l < p) (hs : row.stops ≠ ⊤) : Tendsto (fun k => gompAdd (a k) (r k) row) u atBot := by
  have eq := fun k => gompAdd_eq (shape := a k) (h0 k) hL hl
  have hn : 0 < row.n := hL.1
  have hpr : (p : EReal) ≤ row.r := by have := hL.fair.order.trans hL.fair.last; rwa [hp] at this
  have hlr : (l : EReal) < row.r := (EReal.coe_lt_coe_iff.mpr hlp).trans_le hpr
  have hg : Tendsto (fun k => -a k) u atTop := tendsto_neg_atBot_atTop.comp ha
  have lim : Tendsto (fun k => -a k * (-(p - l) + log (-a k) / -a k) + log 2) u atBot := by
    have h1 : Tendsto (fun k => -(p - l) + log (-a k) / -a k) u (𝓝 (-(p - l) + 0)) := (isLittleO_log_id_atTop.tendsto_div_nhds_zero.comp hg).const_add _
    exact tendsto_atBot_add_const_right _ _ (hg.atTop_mul_neg (by linarith) h1)
  refine tendsto_atBot_mono' u ?_ (Tendsto.const_mul_atBot hn lim)
  filter_upwards [hg.eventually_ge_atTop 1, (entry_small ha hlp).eventually (ge_mem_nhds (show (0 : ℝ) < 1 / 2 by norm_num))] with k k1 k2
  have ak : a k < 0 := by linarith
  rw [eq]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have w : 0 < 1 - live (a k) (r k) l row.r := sub_pos.mpr (live_lt_one (h0 k) hlr)
  have e1 : -a k * (-(p - l) + log (-a k) / -a k) = a k * (p - l) + log (-a k) := by have := ak.ne; field_simp; ring
  have l0 := log_nonneg k1
  rw [e1]
  cases es : row.seen with
  | «at» y =>
    obtain rfl : y = p := by rw [LineRow.starts, es] at hp; exact EReal.coe_eq_coe_iff.mp hp
    have b := entry_share ak (h0 k) k2 hpr
    have c : r k * exp (a k * y) * live (a k) (r k) l y = -a k * (whole (a k) (r k) l * exp (a k * (y - l)) * live (a k) (r k) l y) := by
      have : exp (a k * y) = exp (a k * l) * exp (a k * (y - l)) := by rw [← exp_add]; congr 1; ring
      rw [this, whole]; have := ak.ne; field_simp
    have d : r k * exp (a k * y) * live (a k) (r k) l y ≤ -a k * (2 * exp (a k * (y - l)) * (1 - live (a k) (r k) l row.r)) := by
      rw [c]; exact mul_le_mul_of_nonneg_left b (by linarith)
    have := log_le_log (mul_pos (mul_pos (h0 k) (exp_pos _)) (exp_pos _)) d
    rw [← live_coe, log_mul (neg_pos.mpr ak).ne' (by positivity), log_mul (by positivity) w.ne', log_mul two_ne_zero (exp_pos _).ne', log_exp] at this
    simp only; linarith
  | within p' q =>
    obtain rfl : p' = p := by rw [LineRow.starts, es] at hp; exact hp
    have hq := hL.fair.range _ _ es
    rw [LineRow.stops, es] at hs
    lift q to ℝ using ⟨hs, (bot_le.trans_lt hq).ne'⟩
    have pos : 0 < live (a k) (r k) l p - live (a k) (r k) l q := by
      rw [live_split]; exact mul_pos (exp_pos _) (sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos (h0 k) (grow_pos _ (EReal.coe_lt_coe_iff.mp hq))))))
    have := log_le_log pos (entry_range ak (h0 k) (q := q) k2 hpr)
    rw [log_mul (by positivity) w.ne', log_mul two_ne_zero (exp_pos _).ne', log_exp] at this
    simp only; linarith

/-- A range from the start of a window with an end adds nothing in the end. -/
lemma entry_stay {row : LineRow} (hL : row.Legal) {l q e : ℝ} (hl : row.l = l) (hs : row.seen = .within l q) (hr : row.r = e) : Tendsto (fun k => gompAdd (a k) (r k) row) u (𝓝 0) := by
  have eq := fun k => gompAdd_eq (shape := a k) (h0 k) hL hl
  have hlq := EReal.coe_lt_coe_iff.mp (hL.fair.range _ _ hs)
  have hqe : (q : EReal) ≤ row.r := by have := hL.fair.last; rwa [LineRow.stops, hs] at this
  have l1 : ∀ k, live (a k) (r k) l l = 1 := fun k => by simp [grow]
  simp only [eq, hs, l1]
  have small := (entry_small ha hlq).const_mul 2
  rw [mul_zero] at small
  have key : Tendsto (fun k => (1 - live (a k) (r k) l q) / (1 - live (a k) (r k) l row.r)) u (𝓝 1) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (g := fun k => 1 - 2 * exp (a k * (q - l))) (h := fun _ => 1) (by simpa using small.const_sub 1) tendsto_const_nhds ?_ (.of_forall fun k => ?_)
    · filter_upwards [ha.eventually_lt_atBot 0, (entry_small ha hlq).eventually (ge_mem_nhds (show (0 : ℝ) < 1 / 2 by norm_num))] with k k1 k2
      have w : 0 < 1 - live (a k) (r k) l row.r := sub_pos.mpr (live_lt_one (h0 k) ((EReal.coe_lt_coe_iff.mpr hlq).trans_le hqe))
      have b := entry_range k1 (h0 k) (q := e) k2 hqe
      rw [le_div_iff₀ w]
      rw [hr] at b ⊢; linarith
    · have w : 0 < 1 - live (a k) (r k) l row.r := sub_pos.mpr (live_lt_one (h0 k) ((EReal.coe_lt_coe_iff.mpr hlq).trans_le hqe))
      rw [div_le_one w, hr, live_coe, live_coe]
      rw [hr] at hqe
      have := mul_nonneg (h0 k).le (grow_nonneg (a k) (EReal.coe_le_coe_iff.mp hqe))
      have : exp (-(r k * grow (a k) l e)) ≤ exp (-(r k * grow (a k) l q)) := by rw [exp_le_exp, ← grow_add (a k) l q e]; linarith
      linarith
  have := (key.log one_ne_zero).const_mul row.n
  rw [log_one, mul_zero] at this
  refine this.congr fun k => ?_
  have w : 0 < 1 - live (a k) (r k) l row.r := sub_pos.mpr (live_lt_one (h0 k) ((EReal.coe_lt_coe_iff.mpr hlq).trans_le hqe))
  rw [log_div (sub_pos.mpr (live_lt_one (h0 k) (EReal.coe_lt_coe_iff.mpr hlq))).ne' w.ne']

end Entry

omit α in
/-- A unit still running at `p`, in a window without an end. -/
lemma entry_run {shape rate : ℝ} (hs : shape < 0) (hr : 0 < rate) {row : LineRow} (hL : row.Legal) {l p : ℝ} (hl : row.l = l) (hp : row.starts = p) (hq : row.stops = ⊤) :
    gompAdd shape rate row = -(row.n * whole shape rate l * (1 - exp (shape * (p - l)))) := by
  rw [gompAdd_eq hr hL hl]
  obtain ⟨seen, l', r', n⟩ := row
  cases seen with
  | «at» y => exact absurd hq (EReal.coe_ne_top y)
  | within p' q =>
    obtain rfl : q = ⊤ := hq
    obtain rfl : p' = p := hp
    obtain rfl : r' = ⊤ := top_le_iff.mp hL.2.2.2
    simp only [live_top, sub_zero, log_one, live_coe, log_exp, whole_grow hs]; ring

omit α in
/-- A unit found failed at `q`, in a window without an end. -/
lemma entry_found {shape rate : ℝ} (hs : shape < 0) (hr : 0 < rate) {row : LineRow} (hL : row.Legal) {l q : ℝ} (hl : row.l = l) (hq : row.seen = .within l q) (he : row.r = ⊤) :
    gompAdd shape rate row = row.n * log (1 - exp (-(whole shape rate l * (1 - exp (shape * (q - l)))))) := by
  have l1 : live shape rate l l = 1 := by simp [grow]
  rw [gompAdd_eq hr hL hl, hq, he]
  simp only [live_top, sub_zero, log_one, l1, live_coe, whole_grow hs]

end Surpyval.TruncatedGompRows
