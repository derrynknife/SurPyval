import SurpyvalProofs.MeasureWindowPowerLaws
import Mathlib.Analysis.SpecialFunctions.Stirling

/-!
# A Weibull with a low shape, given a window

For Theorem 38 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`). `powerMean k j a b` is the mean of `X ^ j` under the power law with the
exponent `k`, whose density goes as `x ^ (k - 1)` in the window; in a window from 0 it has all of its mass at 0 if `k ≤ 0`, and the mean is 0. `Placed k j a b` says for a window
without an end that `k < -j` if it starts after 0 and that `k < -j / e` if it starts at 0. For a window with an end it says nothing.

* `powerMean_cont`, `powerMean_lt`, `powerMean_mono`: where it is placed the mean is continuous in `k` and rises with it, strictly unless it is stuck at 0.
* `meanPower_start`, `meanPower_tail`: it is `b ^ j k / (k + j)` in the window `(0, b]`, `k > 0`, and `a ^ j k / (k + j)` in `(a, ∞)`, `a > 0`, `k < -j`.
* `mean_flat`: for `k < 0` and `Placed k j a b` the Weibulls with the shapes `1 / (n + 1)` and the cumulative hazards `(1 - k (n + 1)) x ^ (1 / (n + 1))` have in the limit the mean
  `powerMean k j a b`.
* `whole_to_zero`, `whole_to_top`: in the window `(0, ∞)` the mean of `X ^ j` of these Weibulls goes to 0 if `k < -j / e`, and to infinity if `-j / e < k < 0`.
* `square_large`: in `(a, ∞)`, `a > 0`, their mean square is in the end above any given number, for some `k < -2`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowMomentsFlat

open MeasureWindowMeans MeasureWindowWeibull MeasureWindowMomentsLimits MeasureWindowPowerLaws

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The means of a power law -/

/-- The mean of `X ^ j` for the power law with the exponent `k`, whose density goes as `x ^ (k - 1)` in the window. In a window from 0 it has all of its mass at 0 if `k ≤ 0`. -/
noncomputable def powerMean (k : ℝ) (j : ℕ) (a : ℝ) (b : WithTop ℝ) : ℝ := if a = 0 ∧ k ≤ 0 then 0 else meanPower (fun x => x ^ (k - 1)) j a b

/-- For a window without an end: the exponent is below `-j` if the window starts after 0, and below `-j / e` if it starts at 0. -/
def Placed (k : ℝ) (j : ℕ) (a : ℝ) (b : WithTop ℝ) : Prop := b = ⊤ → (0 < a → k + j < 0) ∧ (a = 0 → k < -(j / exp 1))

variable {k : ℝ} {j : ℕ} {a : ℝ} {b : WithTop ℝ}

lemma powerMean_zero (h : k ≤ 0) : powerMean k j 0 b = 0 := ite_eq_left ⟨rfl, h⟩

lemma powerMean_of (h : 0 < a ∨ 0 < k) : powerMean k j a b = meanPower (fun x => x ^ (k - 1)) j a b :=
  ite_eq_right fun q => h.elim (fun h => h.ne' q.1) fun h => not_lt.mpr q.2 h

lemma Placed.anti {k' : ℝ} (h : Placed k' j a b) (hk : k ≤ k') : Placed k j a b := fun q =>
  ⟨fun p => by linarith [(h q).1 p], fun p => by linarith [(h q).2 p]⟩

lemma Placed.neg (h : Placed k j a b) (h0 : 0 ≤ a) (q : b = ⊤) : k < 0 := by
  have hj := Nat.cast_nonneg (α := ℝ) j
  rcases h0.eq_or_lt with e | l
  · have := (h q).2 e.symm
    have := div_nonneg hj (exp_pos 1).le
    linarith
  · linarith [(h q).1 l]

lemma Placed.near (h : Placed k j a b) (h0 : 0 ≤ a) : ∀ᶠ q in 𝓝 k, Placed q j a b := by
  by_cases q : b = ⊤
  · rcases h0.eq_or_lt with e | l
    · filter_upwards [gt_mem_nhds ((h q).2 e.symm)] with r hr _
      exact ⟨fun p => absurd e p.ne, fun _ => hr⟩
    · filter_upwards [gt_mem_nhds (show k < -(j : ℝ) by linarith [(h q).1 l])] with r hr _
      exact ⟨fun _ => by linarith, fun p => absurd p l.ne'⟩
  · exact Eventually.of_forall fun r q' => absurd q' q

/-- In a window from 0 to `b`. -/
lemma meanPower_start {b : ℝ} (hb : 0 < b) (hk : 0 < k) : meanPower (fun x => x ^ (k - 1)) j 0 b = b ^ j * (k / (k + j)) := by
  have hj := Nat.cast_nonneg (α := ℝ) j
  have i : ∀ r : ℝ, -1 < r → ∫ x in Ioc 0 b, x ^ r = b ^ (r + 1) / (r + 1) := fun r hr => by
    rw [← intervalIntegral.integral_of_le hb.le, integral_rpow (Or.inl hr), zero_rpow (by linarith), sub_zero]
  have e : EqOn (fun x : ℝ => x ^ j * x ^ (k - 1)) (fun x => x ^ (k - 1 + j)) (Ioc 0 b) := fun x hx => by
    simp only; rw [rpow_add hx.1, rpow_natCast, mul_comm]
  rw [meanPower, window_coe, setIntegral_congr_fun measurableSet_Ioc e, i _ (by linarith), i _ (by linarith), sub_add_cancel, show k - 1 + j + 1 = k + j by ring, rpow_add hb,
    rpow_natCast]
  have := (rpow_pos_of_pos hb k).ne'
  have : k + j ≠ 0 := by positivity
  field_simp

/-- In a window from `a` on. -/
lemma meanPower_tail (ha : 0 < a) (h : k + j < 0) : meanPower (fun x => x ^ (k - 1)) j a ⊤ = a ^ j * (k / (k + j)) := by
  have hj := Nat.cast_nonneg (α := ℝ) j
  have e : EqOn (fun x : ℝ => x ^ j * x ^ (k - 1)) (fun x => x ^ (k - 1 + j)) (Ioi a) := fun x hx => by
    simp only; rw [rpow_add (ha.trans hx), rpow_natCast, mul_comm]
  rw [meanPower, window_top, setIntegral_congr_fun measurableSet_Ioi e, integral_Ioi_rpow_of_lt (by linarith) ha, integral_Ioi_rpow_of_lt (by linarith) ha, sub_add_cancel,
    show k - 1 + j + 1 = k + j by ring, rpow_add ha, rpow_natCast]
  have := (rpow_pos_of_pos ha k).ne'
  have : k + j ≠ 0 := h.ne
  have : k ≠ 0 := by linarith
  field_simp

lemma cum_moves {x : ℝ} (hx : 0 < x) : ContinuousAt (fun q => cum q x) k := by
  by_cases h : k = 0
  · subst h
    have d : HasDerivAt (fun q : ℝ => x ^ q) (log x) 0 := by simpa using (hasStrictDerivAt_const_rpow hx 0).hasDerivAt
    have c := d.continuousAt_div
    refine c.congr (Eventually.of_forall fun q => ?_)
    by_cases h : q = 0
    · subst h; simp [cum_coe]
    · simp [cum_coe, h]
  · have c : ContinuousAt (fun q : ℝ => (x ^ q - 1) / q) k := (((hasStrictDerivAt_const_rpow hx k).hasDerivAt.continuousAt).sub continuousAt_const).div continuousAt_id h
    refine c.congr ?_
    filter_upwards [isOpen_ne.mem_nhds h] with q hq
    rw [cum_ne hq]

/-- The means of a power law move smoothly with its exponent. -/
theorem powerMean_cont (hj : 1 ≤ j) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (h : Placed k j a b) : Tendsto (fun q => powerMean q j a b) (𝓝 k) (𝓝 (powerMean k j a b)) := by
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  induction b using WithTop.recTopCoe with
  | top =>
    have k0 := h.neg h0 rfl
    rcases h0.eq_or_lt with e | l
    · subst e
      refine Tendsto.congr' ?_ tendsto_const_nhds
      filter_upwards [gt_mem_nhds k0] with q hq
      rw [powerMean_zero k0.le, powerMean_zero (le_of_lt hq)]
    · have h1 := (h rfl).1 l
      have c : ContinuousAt (fun q : ℝ => a ^ j * (q / (q + j))) k := continuousAt_const.mul (continuousAt_id.div (continuousAt_id.add continuousAt_const) h1.ne)
      rw [powerMean_of (Or.inl l), meanPower_tail l h1]
      refine c.tendsto.congr' ?_
      filter_upwards [gt_mem_nhds (show k < -(j : ℝ) by linarith)] with q hq
      rw [powerMean_of (Or.inl l), meanPower_tail l (by linarith)]
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hl
    rcases h0.eq_or_lt with e | l
    · subst e
      have f : ∀ q : ℝ, powerMean q j 0 b = (b : ℝ) ^ j * (max q 0 / (max q 0 + j)) := fun q => by
        rcases le_or_gt q 0 with h | h
        · rw [powerMean_zero h, max_eq_right h]; simp
        · rw [powerMean_of (Or.inr h), meanPower_start hb h, max_eq_left h.le]
      simp only [f]
      have m : Continuous fun q : ℝ => max q 0 := by fun_prop
      exact (continuousAt_const.mul (m.continuousAt.div (m.continuousAt.add continuousAt_const) (by have := le_max_right k 0; exact (show 0 < max k 0 + (j : ℝ) by linarith).ne'))).tendsto
    · simp only [powerMean_of (Or.inl l)]
      have lt : ∀ q, cum q a < cum q b := fun q => cum_lt h0 hl (Or.inl l) fun q => absurd q WithTop.coe_ne_top
      rw [(meanPower_eq hj (fits_power h0 hb (Or.inl l) j) (fits_power h0 hb (Or.inl l) 0) (lt k)).1]
      refine mean_lim (t := 0) (F := fun q => cum q) (B := fun u => if u ≤ b then 1 else 0) hj (Eventually.of_forall fun q => ⟨fun i _ => fits_power h0 hb (Or.inl l) i, lt q⟩)
        (Eventually.of_forall fun q u _ => alive_le_step (fun u => cum_between h0 (Or.inl l) fun q => absurd q WithTop.coe_ne_top) (lt q) hb u)
        (mean_step (h0.trans hb.le) hj).2 fun u hu _ => ?_
      simp only [alive]
      split_ifs with h1 h2
      · exact tendsto_const_nhds
      · exact tendsto_const_nhds
      · exact (((cum_moves (l.trans hb)).sub (cum_moves hu)).div ((cum_moves (l.trans hb)).sub (cum_moves l)) (sub_pos.mpr (lt k)).ne').tendsto

/-- The means of a power law rise with its exponent, if they are not stuck at 0. -/
theorem powerMean_lt {k' : ℝ} (hj : 1 ≤ j) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (h : Placed k' j a b) (hk : k < k') (hs : 0 < a ∨ 0 < k') :
    powerMean k j a b < powerMean k' j a b := by
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  by_cases q : 0 < a ∨ 0 < k
  · rw [powerMean_of q, powerMean_of hs]
    refine power_mean_rises hj h0 hl q hk fun e => ?_
    rcases h0.eq_or_lt with e' | l
    · have := h.neg h0 e
      have := q.resolve_left (by rw [← e']; exact lt_irrefl _)
      linarith
    · exact (h e).1 l
  · have q1 : a = 0 := le_antisymm (not_lt.mp fun p => q (Or.inl p)) h0
    have q2 : k ≤ 0 := not_lt.mp fun p => q (Or.inr p)
    subst q1
    have hk' := hs.resolve_left (lt_irrefl _)
    rw [powerMean_zero q2, powerMean_of hs]
    induction b using WithTop.recTopCoe with
    | top => exact absurd (h.neg h0 rfl) (not_lt.mpr hk'.le)
    | coe b =>
      have hb : 0 < b := WithTop.coe_lt_coe.mp hl
      rw [meanPower_start hb hk']; positivity

theorem powerMean_mono {k' : ℝ} (hj : 1 ≤ j) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (h : Placed k' j a b) (hk : k ≤ k') : powerMean k j a b ≤ powerMean k' j a b := by
  rcases hk.eq_or_lt with rfl | hk
  · exact le_rfl
  by_cases q : 0 < a ∨ 0 < k'
  · exact (powerMean_lt hj h0 hl h hk q).le
  · have q1 : a = 0 := le_antisymm (not_lt.mp fun p => q (Or.inl p)) h0
    have q2 : k' ≤ 0 := not_lt.mp fun p => q (Or.inr p)
    subst q1
    rw [powerMean_zero q2, powerMean_zero (hk.le.trans q2)]

/-! ## Low shapes -/

lemma flat_exp {β y u : ℝ} (hβ : 0 < β) : (1 - k / β) * (u ^ β - y ^ β) = (β - k) * (cum β u - cum β y) := by
  rw [cum_ne hβ.ne', cum_ne hβ.ne']; field_simp; ring

lemma flat_pos {β : ℝ} (hk : k < 0) (hβ : 0 < β) : 0 < 1 - k / β := by have := div_neg_of_neg_of_pos hk hβ; linarith

/-- Weibulls of a low shape `β` and the rate `1 - k / β` come near to the power law with the exponent `k < 0` in a window that starts after 0. -/
lemma flat_after (hk : k < 0) (hj : 1 ≤ j) (ha : 0 < a) (hl : (a : WithTop ℝ) < b) (h : b = ⊤ → k + j < 0) :
    Tendsto (fun β => meanPower (rate (1 - k / β) β) j a b) (𝓝[>] 0) (𝓝 (meanPower (fun x => x ^ (k - 1)) j a b)) := by
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  have good : ∀ᶠ β : ℝ in 𝓝[>] 0, (∀ i ≤ j, Fits (fail (1 - k / β) β) (rate (1 - k / β) β) i a b) ∧ fail (1 - k / β) β a < fail (1 - k / β) β b := by
    filter_upwards [self_mem_nhdsWithin] with β hβ
    exact ⟨fun i _ => fits (flat_pos hk hβ) hβ ha.le hl i, fail_lt (flat_pos hk hβ) hβ ha.le hl⟩
  have lim : ∀ y u : ℝ, 0 < y → 0 < u → Tendsto (fun β => (1 - k / β) * (u ^ β - y ^ β)) (𝓝[>] 0) (𝓝 (-k * (log u - log y))) := fun y u hy hu => by
    have c : ContinuousAt (fun β : ℝ => (β - k) * (cum β u - cum β y)) 0 := (continuousAt_id.sub continuousAt_const).mul ((cum_moves hu).sub (cum_moves hy))
    have v : (0 - k) * (cum 0 u - cum 0 y) = -k * (log u - log y) := by rw [cum_coe, cum_coe, ite_eq_left rfl, ite_eq_left rfl]; ring
    have t := c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simp only [v] at t
    refine t.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with β hβ
    rw [flat_exp hβ]
  have rat : ∀ q u : ℝ, 0 < u → u ^ q / a ^ q = exp (q * (log u - log a)) := fun q u hu => by
    rw [rpow_def_of_pos hu, rpow_def_of_pos ha, ← exp_sub]; congr 1; ring
  have pw : ∀ u : ℝ, 0 < u → Tendsto (fun β => exp (-((1 - k / β) * (u ^ β - a ^ β)))) (𝓝[>] 0) (𝓝 (u ^ k / a ^ k)) := fun u hu => by
    have := (continuous_exp.tendsto _).comp (lim a u ha hu).neg
    rw [rat k u hu, show k * (log u - log a) = -(-k * (log u - log a)) by ring]
    exact this
  have split : ∀ β u : ℝ, exp (-((1 - k / β) * u ^ β)) = exp (-((1 - k / β) * (u ^ β - a ^ β))) * exp (-((1 - k / β) * a ^ β)) := fun β u => by
    rw [← exp_add]; congr 1; ring
  have ak := rpow_pos_of_pos ha k
  induction b using WithTop.recTopCoe with
  | top =>
    have h := h rfl
    have lt := cum_lt ha.le hl (Or.inl ha) fun _ => hk
    rw [(meanPower_eq hj (fits_tail ha j h) (fits_tail ha 0 (by simpa using hk)) lt).1]
    set r := (k - j) / 2 with hr
    have r0 : r < 0 := by linarith
    have rj : r + j < 0 := by linarith
    have kr : k < r := by linarith
    have ltr := cum_lt ha.le hl (Or.inl ha) fun _ => r0
    have tail : ∀ q : ℝ, q < 0 → ∀ u : ℝ, ¬u ≤ a → alive (cum q) a ⊤ u = u ^ q / a ^ q := fun q hq u hu => by
      rw [alive, ite_eq_right hu, ite_eq_right (not_le.mpr (WithTop.coe_lt_top u)), cum_top, cum_ne hq.ne, cum_ne hq.ne]
      rw [show -1 / q - (u ^ q - 1) / q = u ^ q * (-1 / q) by ring, show -1 / q - (a ^ q - 1) / q = a ^ q * (-1 / q) by ring]
      exact mul_div_mul_right _ _ (div_ne_zero (by norm_num) hq.ne)
    refine mean_lim (t := 0) (F := fun β => fail (1 - k / β) β) (B := fun u => alive (cum r) a ⊤ u) hj good ?_
      (meanPower_eq hj (fits_tail ha j rj) (fits_tail ha 0 (by simpa using r0)) ltr).2 fun u hu _ => ?_
    · have t : Tendsto (fun β => (β - k) * a ^ β) (𝓝[>] 0) (𝓝 (-k)) := by
        have c : ContinuousAt (fun β : ℝ => (β - k) * a ^ β) 0 := (continuousAt_id.sub continuousAt_const).mul (hasStrictDerivAt_const_rpow ha 0).hasDerivAt.continuousAt
        simpa using c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      filter_upwards [self_mem_nhdsWithin, t.eventually (lt_mem_nhds (show -r < -k by linarith))] with β hβ hlow u hu
      have hβ : 0 < β := hβ
      rw [abs_of_nonneg (alive_mem (fun u => fail_between (flat_pos hk hβ) hβ ha.le) (fail_lt (flat_pos hk hβ) hβ ha.le hl) u).1]
      by_cases h1 : u ≤ a
      · simp only [alive, ite_eq_left h1, le_rfl]
      · have hau := not_le.mp h1
        rw [alive_top, ite_eq_right h1, tail r r0 u h1, rat r u hu]
        refine exp_le_exp.mpr ?_
        have l0 : 0 < log u - log a := sub_pos.mpr (log_lt_log ha hau)
        have e1 : u ^ β - a ^ β = a ^ β * (exp (β * (log u - log a)) - 1) := by
          rw [mul_sub, mul_one, rpow_def_of_pos hu, rpow_def_of_pos ha, ← exp_add]; congr 2; ring
        have e2 := add_one_le_exp (β * (log u - log a))
        have aβ := rpow_pos_of_pos ha β
        have e3 : (β - k) * a ^ β * (log u - log a) ≤ (1 - k / β) * (u ^ β - a ^ β) := by
          rw [e1]
          have : (β - k) * a ^ β * (log u - log a) = (1 - k / β) * (a ^ β * (β * (log u - log a))) := by field_simp
          rw [this]
          exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith) aβ.le) (flat_pos hk hβ).le
        nlinarith [mul_lt_mul_of_pos_right hlow l0]
    · by_cases h1 : u ≤ a
      · simp only [alive, ite_eq_left h1]; exact tendsto_const_nhds
      · rw [tail k hk u h1]
        simp only [alive_top, ite_eq_right h1]
        exact pw u hu
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hl
    have lt := cum_lt (k := k) ha.le hl (Or.inl ha) fun q => absurd q WithTop.coe_ne_top
    rw [(meanPower_eq hj (fits_power ha.le hb (Or.inl ha) j) (fits_power ha.le hb (Or.inl ha) 0) lt).1]
    refine mean_lim (t := 0) (F := fun β => fail (1 - k / β) β) (B := fun u => if u ≤ b then 1 else 0) hj good ?_ (mean_step (ha.trans hb).le hj).2 fun u hu _ => ?_
    · filter_upwards [self_mem_nhdsWithin] with β hβ u _
      exact alive_le_step (fun u => fail_between (flat_pos hk hβ) hβ ha.le) (fail_lt (flat_pos hk hβ) hβ ha.le hl) hb u
    · simp only [alive_coe]
      rw [alive]
      simp only [WithTop.coe_le_coe]
      split_ifs with h1 h2
      · exact tendsto_const_nhds
      · exact tendsto_const_nhds
      · have bk : b ^ k < a ^ k := rpow_lt_rpow_of_neg ha hb hk
        have t := ((pw u hu).sub (pw b (ha.trans hb))).div (tendsto_const_nhds (x := (1 : ℝ)).sub (pw b (ha.trans hb))) (by
          rw [sub_ne_zero]; exact ((div_lt_one ak).mpr bk).ne')
        have e : (cum k b - cum k u) / (cum k b - cum k a) = (u ^ k / a ^ k - b ^ k / a ^ k) / (1 - b ^ k / a ^ k) := by
          rw [cum_ne hk.ne, cum_ne hk.ne, cum_ne hk.ne]
          have p1 : a ^ k - b ^ k ≠ 0 := (sub_pos.mpr bk).ne'
          have p2 : b ^ k - 1 - (a ^ k - 1) ≠ 0 := by intro q; apply p1; linarith
          have p3 : 1 - b ^ k / a ^ k ≠ 0 := by rw [sub_ne_zero]; exact ((div_lt_one ak).mpr bk).ne'
          rw [← sub_div, ← sub_div, div_div_div_cancel_right₀ hk.ne, div_eq_div_iff p2 p3]
          field_simp; ring
        rw [e]
        refine t.congr fun β => ?_
        have g := (exp_pos (-((1 - k / β) * a ^ β))).ne'
        simp only [Pi.div_apply]
        rw [split β u, split β b, ← sub_mul, show ∀ x y : ℝ, y - x * y = (1 - x) * y from fun x y => by ring, mul_div_mul_right _ _ g]

/-- In a window with an end a Weibull's means are below those of the power law `x ^ (β - 1)`. -/
lemma mean_lt_power {c β b : ℝ} (hc : 0 < c) (hβ : 0 < β) (h0 : 0 ≤ a) (hb : a < b) (hj : 1 ≤ j) : meanPower (rate c β) j a b < meanPower (fun x => x ^ (β - 1)) j a b := by
  have hl : (a : WithTop ℝ) < b := WithTop.coe_lt_coe.mpr hb
  refine (mean_rate (half_pos hc) (half_lt_self hc) hβ h0 hl hj).trans_le (ge_of_tendsto (mean_slow hβ h0 hb hj) ?_)
  filter_upwards [Ioo_mem_nhdsGT (half_pos hc)] with d hd
  exact (mean_rate hd.1 hd.2 hβ h0 hl hj).le

lemma mean_nonneg {c β : ℝ} (hc : 0 < c) (hβ : 0 < β) (h0 : 0 ≤ a) : 0 ≤ meanPower (rate c β) j a b := by
  refine div_nonneg ?_ ?_
  · exact setIntegral_nonneg (window_meas _ _) fun x hx => mul_nonneg (pow_nonneg (h0.trans hx.1.le) j) (rate_pos hc hβ (h0.trans_lt hx.1)).le
  · exact setIntegral_nonneg (window_meas _ _) fun x hx => (rate_pos hc hβ (h0.trans_lt hx.1)).le

/-- In a window from 0 with an end the mass goes to 0. -/
lemma flat_start {b : ℝ} (hk : k < 0) (hj : 1 ≤ j) (hb : 0 < b) : Tendsto (fun β => meanPower (rate (1 - k / β) β) j 0 b) (𝓝[>] 0) (𝓝 0) := by
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  have t : Tendsto (fun β : ℝ => b ^ j * (β / (β + j))) (𝓝[>] 0) (𝓝 0) := by
    have c : ContinuousAt (fun β : ℝ => b ^ j * (β / (β + j))) 0 := continuousAt_const.mul (continuousAt_id.div (continuousAt_id.add continuousAt_const)
      (show (0 : ℝ) + j ≠ 0 by rw [zero_add]; exact hj'.ne'))
    simpa using c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  refine squeeze_zero' ?_ ?_ t
  · filter_upwards [self_mem_nhdsWithin] with β hβ
    exact mean_nonneg (flat_pos hk hβ) hβ le_rfl
  · filter_upwards [self_mem_nhdsWithin] with β hβ
    rw [← meanPower_start hb hβ]
    exact (mean_lt_power (flat_pos hk hβ) hβ le_rfl hb hj).le

/-! ## All ages from 0 to infinity: Stirling's formula -/

/-- The mean of `X ^ j` of the Weibull with the rate `c` and the shape `1 / (n + 1)`. -/
lemma whole_mean {c : ℝ} (hc : 0 < c) (n : ℕ) (j : ℕ) : meanPower (rate c (1 / (n + 1))) j 0 ⊤ = (j * (n + 1)).factorial / c ^ (j * (n + 1)) := by
  have n0 : (0 : ℝ) < n + 1 := by positivity
  have hβ : (0 : ℝ) < 1 / (n + 1) := by positivity
  have hj := Nat.cast_nonneg (α := ℝ) j
  have t := (fits hc hβ le_rfl (WithTop.coe_lt_top 0) 0).parts
  simp only [pow_zero, one_mul, Nat.cast_zero, zero_mul, integral_zero, add_zero] at t
  rw [meanPower, t, fail_top, fail_coe, zero_rpow hβ.ne', mul_zero, neg_zero, exp_zero, sub_self, sub_zero, div_one, window_top]
  have e : EqOn (fun x : ℝ => x ^ j * rate c (1 / (n + 1)) x) (fun x => c * (1 / (n + 1)) * (x ^ (1 / ((n : ℝ) + 1) - 1 + j) * exp (-c * x ^ (1 / ((n : ℝ) + 1))))) (Ioi 0) :=
    fun x hx => by
      simp only [rate]; rw [rpow_add hx, rpow_natCast, neg_mul]; ring
  rw [setIntegral_congr_fun measurableSet_Ioi e, integral_const_mul, integral_rpow_mul_exp_neg_mul_rpow hβ (by linarith) hc]
  have e1 : (1 / ((n : ℝ) + 1) - 1 + j + 1) / (1 / (n + 1)) = ((j * (n + 1) : ℕ) : ℝ) + 1 := by push_cast; field_simp; ring
  have e2 : -(1 / ((n : ℝ) + 1) - 1 + j + 1) / (1 / (n + 1)) = -(((j * (n + 1) : ℕ) : ℝ) + 1) := by rw [neg_div, e1]
  rw [e1, e2, Gamma_nat_eq_factorial, rpow_neg hc.le, rpow_add_one hc.ne', rpow_natCast]
  have := (pow_pos hc (j * (n + 1))).ne'
  field_simp

lemma factorial_le {N : ℕ} (hN : 1 ≤ N) : (N.factorial : ℝ) ≤ exp 1 * N * (N / exp 1) ^ N := by
  obtain ⟨M, rfl⟩ := Nat.exists_eq_add_of_le' hN
  have h := Stirling.stirlingSeq'_antitone (Nat.zero_le M)
  simp only [Function.comp, Nat.succ_eq_add_one, zero_add] at h
  rw [Stirling.stirlingSeq_one, Stirling.stirlingSeq] at h
  have p : (0 : ℝ) < ((M + 1 : ℕ) : ℝ) := by positivity
  have p1 : 0 < √(2 * ((M + 1 : ℕ) : ℝ)) * (((M + 1 : ℕ) : ℝ) / exp 1) ^ (M + 1) := by positivity
  rw [div_le_iff₀ p1] at h
  refine h.trans ?_
  rw [Real.sqrt_mul (by norm_num), show exp 1 / √2 * (√2 * √((M + 1 : ℕ) : ℝ) * (((M + 1 : ℕ) : ℝ) / exp 1) ^ (M + 1)) =
    exp 1 * √((M + 1 : ℕ) : ℝ) * (((M + 1 : ℕ) : ℝ) / exp 1) ^ (M + 1) by field_simp]
  have h1 : (1 : ℝ) ≤ ((M + 1 : ℕ) : ℝ) := by exact_mod_cast hN
  have : √((M + 1 : ℕ) : ℝ) ≤ ((M + 1 : ℕ) : ℝ) := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩
  gcongr

/-- If `-k` is above `j / e`, the mean of `X ^ j` goes to 0. -/
lemma whole_to_zero (hj : 1 ≤ j) (hk : k < -(j / exp 1)) : Tendsto (fun n : ℕ => meanPower (rate (1 - k * (n + 1)) (1 / (n + 1))) j 0 ⊤) atTop (𝓝 0) := by
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  have e0 := exp_pos 1
  have l0 : 0 < j / exp 1 := by positivity
  have k0 : 0 < -k := by linarith
  have hk0 : k ≠ 0 := by linarith
  set q := j / exp 1 / -k with hq
  have q0 : 0 < q := by positivity
  have q1 : q < 1 := (div_lt_one k0).mpr (by linarith)
  have pow : Tendsto (fun N : ℕ => exp 1 * (N * q ^ N)) atTop (𝓝 0) := by
    simpa using (tendsto_self_mul_const_pow_of_abs_lt_one (by rwa [abs_of_pos q0])).const_mul (exp 1)
  have sub : Tendsto (fun n : ℕ => j * (n + 1)) atTop atTop := tendsto_atTop_mono (fun n => n.le_succ.trans (Nat.le_mul_of_pos_left _ hj)) tendsto_id
  refine squeeze_zero (fun n => ?_) (fun n => ?_) (pow.comp sub)
  · have : (0 : ℝ) < 1 - k * (n + 1) := by have := mul_pos k0 (show (0 : ℝ) < n + 1 by positivity); linarith
    exact mean_nonneg this (by positivity) le_rfl
  · have n0 : (0 : ℝ) < n + 1 := by positivity
    have c0 : 0 < -k * (n + 1) := by positivity
    have c1 : -k * (n + 1) ≤ 1 - k * (n + 1) := by linarith
    have cpos : (0 : ℝ) < 1 - k * (n + 1) := by linarith
    rw [whole_mean cpos]
    have N1 : 1 ≤ j * (n + 1) := Nat.mul_pos hj n.succ_pos
    have f := factorial_le N1
    have e : ((j * (n + 1) : ℕ) : ℝ) / exp 1 = q * (-k * (n + 1)) := by rw [hq]; push_cast; have := hk0; field_simp
    simp only [Function.comp]
    rw [div_le_iff₀ (by positivity)]
    refine f.trans ?_
    rw [e, mul_pow]
    have : (-k * (n + 1)) ^ (j * (n + 1)) ≤ (1 - k * (n + 1)) ^ (j * (n + 1)) := pow_le_pow_left₀ c0.le c1 _
    calc _ = exp 1 * (((j * (n + 1) : ℕ) : ℝ) * q ^ (j * (n + 1))) * (-k * (n + 1)) ^ (j * (n + 1)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left this (by positivity)

/-- If `-k` is below `j / e`, it grows without limit. -/
lemma whole_to_top (hk : k < 0) (hk' : -(j / exp 1) < k) : Tendsto (fun n : ℕ => meanPower (rate (1 - k * (n + 1)) (1 / (n + 1))) j 0 ⊤) atTop atTop := by
  have e0 := exp_pos 1
  have hj' : (0 : ℝ) < j := by
    rcases (Nat.cast_nonneg (α := ℝ) j).eq_or_lt with h | h
    · rw [← h, zero_div, neg_zero] at hk'; linarith
    · exact h
  have hj : 1 ≤ j := by exact_mod_cast hj'
  have k0 : 0 < -k := by linarith
  have l0 : 0 < j / exp 1 := by positivity
  have lim : Tendsto (fun n : ℕ => (j / exp 1) * (n + 1) / (1 - k * (n + 1)) : ℕ → ℝ) atTop (𝓝 (j / exp 1 / -k)) := by
    have t : Tendsto (fun n : ℕ => j / exp 1 / (1 / ((n : ℝ) + 1) - k)) atTop (𝓝 (j / exp 1 / (0 - k))) :=
      tendsto_const_nhds.div (tendsto_one_div_add_atTop_nhds_zero_nat.sub_const k) (by linarith)
    rw [zero_sub] at t
    refine t.congr fun n => ?_
    have n0 : (0 : ℝ) < n + 1 := by positivity
    have : (0 : ℝ) < 1 - k * (n + 1) := by nlinarith
    have h1 : (1 : ℝ) / (n + 1) - k = (1 - k * (n + 1)) / (n + 1) := by field_simp
    rw [h1, div_div_eq_mul_div]
  obtain ⟨q, hq1, hq⟩ := exists_between (show 1 < j / exp 1 / -k from (one_lt_div k0).mpr (by linarith))
  have sub : Tendsto (fun n : ℕ => j * (n + 1)) atTop atTop := tendsto_atTop_mono (fun n => n.le_succ.trans (Nat.le_mul_of_pos_left _ hj)) tendsto_id
  refine tendsto_atTop_mono' atTop ?_ ((tendsto_pow_atTop_atTop_of_one_lt hq1).comp sub)
  filter_upwards [lim.eventually (lt_mem_nhds hq)] with n hn
  have n0 : (0 : ℝ) < n + 1 := by positivity
  have c0 : (0 : ℝ) < 1 - k * (n + 1) := by nlinarith
  rw [whole_mean c0, Function.comp, le_div_iff₀ (by positivity), ← mul_pow]
  have N0 : (0 : ℝ) < ((j * (n + 1) : ℕ) : ℝ) := by exact_mod_cast Nat.mul_pos hj n.succ_pos
  have f := pow_div_factorial_le_exp _ N0.le (j * (n + 1))
  have g : (((j * (n + 1) : ℕ) : ℝ) / exp 1) ^ (j * (n + 1)) ≤ (j * (n + 1)).factorial := by
    rw [div_le_iff₀ (by positivity)] at f
    rw [div_pow, ← exp_natCast_mul, mul_one, div_le_iff₀ (exp_pos _)]; linarith
  refine (pow_le_pow_left₀ (by positivity) ?_ _).trans g
  have := ((lt_div_iff₀ c0).mp hn).le
  push_cast
  calc _ ≤ _ := this
    _ = _ := by ring

/-! ## In any window -/

lemma one_over : Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1)) atTop (𝓝[>] 0) :=
  tendsto_nhdsWithin_iff.mpr ⟨tendsto_one_div_add_atTop_nhds_zero_nat, Eventually.of_forall fun n => by simp only [mem_Ioi]; positivity⟩

/-- **Low shapes**: along the shapes `1 / (n + 1)`, with the rates `1 - k (n + 1)`, `k < 0`, the means go to those of the power law with the exponent `k`. -/
theorem mean_flat (hk : k < 0) (hj : 1 ≤ j) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (h : Placed k j a b) :
    Tendsto (fun n : ℕ => meanPower (rate (1 - k * (n + 1)) (1 / (n + 1))) j a b) atTop (𝓝 (powerMean k j a b)) := by
  have e : ∀ n : ℕ, 1 - k / (1 / ((n : ℝ) + 1)) = 1 - k * (n + 1) := fun n => by rw [div_div_eq_mul_div, div_one]
  rcases h0.eq_or_lt with q | l
  · subst q
    rw [powerMean_zero hk.le]
    induction b using WithTop.recTopCoe with
    | top => exact whole_to_zero hj ((h rfl).2 rfl)
    | coe b => exact ((flat_start hk hj (WithTop.coe_lt_coe.mp hl)).comp one_over).congr fun n => by rw [Function.comp, e]
  · rw [powerMean_of (Or.inl l)]
    exact ((flat_after hk hj l hl fun q => (h q).1 l).comp one_over).congr fun n => by rw [Function.comp, e]

/-- In a window `(a, ∞)` with `a > 0` the mean square is as large as one likes, along some exponent below -2. -/
lemma square_large (ha : 0 < a) (K : ℝ) : ∃ k < -2, ∀ᶠ n : ℕ in atTop, K < meanPower (rate (1 - k * (n + 1)) (1 / (n + 1))) 2 a ⊤ := by
  have L0 : 0 < (|K| + 1) / a ^ 2 := by positivity
  set d := 2 / ((|K| + 1) / a ^ 2) with hd
  have d0 : 0 < d := by positivity
  refine ⟨-2 - d, by linarith, ?_⟩
  have p : Placed (-2 - d) 2 a ⊤ := fun _ => ⟨fun _ => by push_cast; linarith, fun q => absurd q ha.ne'⟩
  refine (mean_flat (by linarith) (by norm_num) ha.le (WithTop.coe_lt_top a) p).eventually (lt_mem_nhds ?_)
  rw [powerMean_of (Or.inl ha), meanPower_tail ha (by push_cast; linarith)]
  have : (-2 - d) / (-2 - d + ((2 : ℕ) : ℝ)) = 1 + (|K| + 1) / a ^ 2 := by
    rw [show -2 - d + ((2 : ℕ) : ℝ) = -d by push_cast; ring, hd]
    field_simp; ring
  rw [this, mul_add, mul_div_cancel₀ _ (by positivity)]
  have := le_abs_self K
  have : 0 < a ^ 2 := by positivity
  linarith

end Surpyval.MeasureWindowMomentsFlat

#print axioms Surpyval.MeasureWindowMomentsFlat.mean_flat
#print axioms Surpyval.MeasureWindowMomentsFlat.square_large
#print axioms Surpyval.MeasureWindowMomentsFlat.whole_to_top
