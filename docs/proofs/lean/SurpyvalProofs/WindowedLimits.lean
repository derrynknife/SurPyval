import SurpyvalProofs.WindowedRows

/-!
# What a row adds where the law inside the windows becomes exponential, or flat

The page "Proofs for Fits to Truncated Data" (`docs/proofs/truncated.rst`), cases 1, 2a and 2b of the proof of Theorem 1. The members run off along any
filter, and the rate at which the density falls tends to one number `H` at every time.

* `ch_tends`: the chance of a stretch over the density at the time 0 tends to the integral of `e^(-H y)` over it. The upper end can be `∞` if `H > 0`.
* `falling_tends`, `falling_sinks`: every row tends to what the limit law gives it, or one that this law rules out falls without end.
* `level_ends`: the same with `H = 0` and every age far above the mode.
* `flat_tends`, `flat_sinks`: the spread grows and `b` of the page tends to a number.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.WindowedLimits

open FirstPageLaw FirstPageExists WindowedLaw WindowedRows
open FirstPageRows hiding ell

/-! ## The integral of `e^(-H y)` -/

lemma power_coe (H : ℝ) {a b : ℝ} (h : a ≤ b) : power H a b = ∫ y in a..b, exp (-(H * y)) := by
  rw [intervalIntegral.integral_of_le h, integral_Ioc_eq_integral_Ioo, power]
  congr 2; ext y; simp

lemma power_top {H : ℝ} (hH : 0 < H) (a : ℝ) : power H a ⊤ = exp (-(H * a)) / H := by
  have := integral_exp_mul_Ioi (show -H < 0 by linarith) a
  rw [power, show {y : ℝ | ((a : ℝ) : EReal) < y ∧ (y : EReal) < ⊤} = Ioi a by ext y; simp [EReal.coe_lt_top]]
  simp only [neg_mul] at this
  rw [this]; field_simp

lemma power_coe_pos (H : ℝ) {a b : ℝ} (h : a < b) : 0 < power H a b := by
  rw [power_coe H h.le]
  exact intervalIntegral.intervalIntegral_pos_of_pos_on ((by fun_prop : Continuous fun y => exp (-(H * y))).intervalIntegrable _ _)
    (fun y _ => exp_pos _) h

lemma power_pos {H : ℝ} {a : ℝ} {b : EReal} (h : (a : EReal) < b) (hb : b ≠ ⊤ ∨ 0 < H) : 0 < power H a b := by
  induction b with
  | bot => exact absurd h (by simp)
  | coe b => exact power_coe_pos H (EReal.coe_lt_coe_iff.mp h)
  | top =>
    have hH := hb.resolve_left (by simp)
    rw [power_top hH]; positivity

lemma power_zero {a b : ℝ} (h : a ≤ b) : power 0 a b = b - a := by
  rw [power_coe 0 h]; simp

lemma power_real {H : ℝ} (hH : H ≠ 0) {a b : ℝ} (h : a ≤ b) : power H a b = (exp (-(H * a)) - exp (-(H * b))) / H := by
  rw [power_coe H h]
  have d : ∀ y ∈ uIcc a b, HasDerivAt (fun y => -exp (-(H * y)) / H) (exp (-(H * y))) y := fun y _ => by
    have h1 : HasDerivAt (fun y => -(H * y)) (-H) y := ((hasDerivAt_id' y).const_mul H).neg.congr_deriv (by ring)
    refine (h1.exp.neg.div_const H).congr_deriv ?_
    field_simp
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d ((by fun_prop : Continuous fun y => exp (-(H * y))).intervalIntegrable _ _)]
  ring

/-! ## The chance of a stretch as the rate tends to a number -/

variable {L : Law}

lemma ch_integral (p : ℝ × ℝ) (a b : ℝ) : ch L p a b = ∫ y in a..b, de L p y := by
  have d : ∀ y ∈ uIcc a b, HasDerivAt (fun y => L.F (p.2 * y - p.1)) (de L p y) y := fun y _ => by
    have h1 : HasDerivAt (fun y => p.2 * y - p.1) p.2 y := by simpa using ((hasDerivAt_id y).const_mul p.2).sub_const p.1
    exact ((L.hasDeriv_F _).comp y h1).congr_deriv (by unfold de; ring)
  have c : Continuous (de L p) := by unfold de; exact continuous_const.mul (L.continuous_φ.comp (by fun_prop))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (c.intervalIntegrable _ _)]
  exact ch_coe L p a b

variable {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) {H : ℝ} (hρ : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 (-H)))

include hF hρ

lemma de_ratio (a y : ℝ) : Tendsto (fun p => de L p y / de L p a) F (𝓝 (exp (-(H * (y - a))))) := by
  have t : ∀ x : ℝ, Tendsto (fun p => exp (rate L p x * (y - a))) F (𝓝 (exp (-(H * (y - a))))) := fun x => by
    have := (((hρ x).mul_const (y - a)).rexp)
    rwa [neg_mul] at this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (t y) (t a) ?_ ?_
  · filter_upwards [hF] with p hp
    rw [le_div_iff₀ (de_pos hp a), mul_comm]; exact le_de hp a y
  · filter_upwards [hF] with p hp
    rw [div_le_iff₀ (de_pos hp a), mul_comm]; exact de_le hp a y

lemma de_tends (y : ℝ) : Tendsto (fun p => de L p y / de L p 0) F (𝓝 (exp (-(H * y)))) := by
  simpa using de_ratio hF hρ 0 y

lemma ch_tends_coe {a b : ℝ} (h : a < b) : Tendsto (fun p => ch L p a b / de L p 0) F (𝓝 (power H a b)) := by
  set J : ℝ → ℝ := fun r => ∫ y in a..b, exp (r * (y - a)) with hJ
  have cJ : Continuous J := intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (by fun_prop) a b
  have t : ∀ x : ℝ, Tendsto (fun p => de L p a / de L p 0 * J (rate L p x)) F (𝓝 (power H a b)) := fun x => by
    have := (de_tends hF hρ a).mul ((cJ.tendsto (-H)).comp (hρ x))
    refine this.trans (le_of_eq (congrArg 𝓝 ?_))
    rw [power_coe H h.le, hJ, ← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr fun y _ => ?_
    rw [← exp_add]; ring_nf
  have c1 : ∀ p : ℝ × ℝ, Continuous (de L p) := fun p => by unfold de; exact continuous_const.mul (L.continuous_φ.comp (by fun_prop))
  have c2 : ∀ r : ℝ, Continuous fun y => exp (r * (y - a)) := fun r => by fun_prop
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (t b) (t a) ?_ ?_
  · filter_upwards [hF] with p hp
    rw [div_mul_eq_mul_div, div_le_div_iff_of_pos_right (de_pos hp 0), ch_integral, hJ, ← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_mono_on h.le (((c2 _).const_mul _).intervalIntegrable _ _) ((c1 p).intervalIntegrable _ _) fun y hy => ?_
    refine le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (de_pos hp a).le) (le_de hp a y)
    exact mul_le_mul_of_nonneg_right ((rate_anti hp).antitone hy.2) (sub_nonneg.mpr hy.1)
  · filter_upwards [hF] with p hp
    rw [div_mul_eq_mul_div, div_le_div_iff_of_pos_right (de_pos hp 0), ch_integral, hJ, ← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_mono_on h.le ((c1 p).intervalIntegrable _ _) (((c2 _).const_mul _).intervalIntegrable _ _) fun y _ => de_le hp a y

lemma ch_tends_top (hH : 0 < H) (a : ℝ) : Tendsto (fun p => ch L p a ⊤ / de L p 0) F (𝓝 (power H a ⊤)) := by
  rw [tendsto_order]
  constructor
  · intro c hc
    -- a long stretch has nearly all
    have lim : Tendsto (fun M : ℝ => (exp (-(H * a)) - exp (-(H * M))) / H) atTop (𝓝 (power H a ⊤)) := by
      have := ((tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hH)).const_sub (exp (-(H * a)))).div_const H
      rw [power_top hH]; simpa [Function.comp] using this
    obtain ⟨M, h1, h2⟩ := ((lim.eventually (lt_mem_nhds hc)).and (eventually_gt_atTop a)).exists
    rw [← power_real hH.ne' h2.le] at h1
    filter_upwards [hF, (ch_tends_coe hF hρ h2).eventually (lt_mem_nhds h1)] with p hp h3
    exact h3.trans_le ((div_le_div_iff_of_pos_right (de_pos hp 0)).mpr (ch_mono hp le_rfl le_top))
  · intro c hc
    have lim : Tendsto (fun p => de L p a / de L p 0 / -rate L p a) F (𝓝 (power H a ⊤)) := by
      have := (de_tends hF hρ a).div (hρ a).neg (by simpa using hH.ne')
      rw [neg_neg] at this
      rw [power_top hH]; exact this
    filter_upwards [hF, lim.eventually (gt_mem_nhds hc), (hρ a).eventually (gt_mem_nhds (show -H < 0 by linarith))] with p hp h3 h4
    refine lt_of_le_of_lt ?_ h3
    have h0 : 0 < p.2 := hp
    have r := mul_lt_mul_of_pos_left (L.rise_top (p.2 * a - p.1)) h0
    rw [div_right_comm, div_le_div_iff_of_pos_right (de_pos hp 0), le_div_iff₀ (by linarith), ch_top]
    unfold rate de; nlinarith

/-- The chance of a stretch, over the density at the time 0, tends to the integral of `e^(-H y)`. -/
lemma ch_tends {a : ℝ} {b : EReal} (h : (a : EReal) < b) (hb : b ≠ ⊤ ∨ 0 < H) :
    Tendsto (fun p => ch L p a b / de L p 0) F (𝓝 (power H a b)) := by
  induction b with
  | bot => exact absurd h (by simp)
  | coe b => exact ch_tends_coe hF hρ (EReal.coe_lt_coe_iff.mp h)
  | top => exact ch_tends_top hF hρ (hb.resolve_left (by simp)) a

omit hF hρ in
/-- A row as a log of two ratios. -/
lemma value_ratio {row : LineRow} (h : Wide row) {p : ℝ × ℝ} (hp : p ∈ half) :
    value L p row = row.n * (log ((match row.seen with
      | .at y => de L p y
      | .within a b => ch L p a b) / de L p 0) - log (ch L p row.l row.r / de L p 0)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hlr, h⟩ := h
  have h0 := de_pos (L := L) hp 0
  have h1 := ch_pos (L := L) hp hlr
  cases seen with
  | «at» y =>
    simp only [value]
    rw [log_div (de_pos hp y).ne' h0.ne', log_div h1.ne' h0.ne']; ring
  | within a b =>
    simp only [value]
    rw [log_div (ch_pos hp h.2.1).ne' h0.ne', log_div h1.ne' h0.ne']; ring

/-- A row whose window starts at a number adds in the limit what the exponential law gives it. The window ends at a number too, or `H > 0`. -/
lemma power_row {row : LineRow} (h : Wide row) (hl : row.l ≠ ⊥) (hr : row.r ≠ ⊤ ∨ 0 < H) :
    Tendsto (fun p => value L p row) F (𝓝 (powerTerm H row)) := by
  refine Tendsto.congr' (hF.mono fun p hp => (value_ratio h hp).symm) ?_
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hlr, h⟩ := h
  simp only at hl hr hlr h
  lift l to ℝ using ⟨ne_top_of_lt hlr, hl⟩
  have q0 := power_pos hlr hr
  have t2 := (ch_tends hF hρ hlr hr).log q0.ne'
  cases seen with
  | «at» y =>
    simp only [powerTerm]
    rw [log_div (exp_pos _).ne' q0.ne']
    exact (((de_tends hF hρ y).log (exp_pos _).ne').sub t2).const_mul n
  | within a b =>
    obtain ⟨h1, h2, h3, -⟩ := h
    have ha : a ≠ ⊥ := fun e => by rw [e] at h1; simp at h1
    lift a to ℝ using ⟨ne_top_of_lt h2, ha⟩
    have hb : b ≠ ⊤ ∨ 0 < H := hr.imp_left fun hr e => hr (top_le_iff.mp (e ▸ h3))
    simp only [powerTerm]
    rw [log_div (power_pos h2 hb).ne' q0.ne']
    exact (((ch_tends hF hρ h2 hb).log (power_pos h2 hb).ne').sub t2).const_mul n

/-! ### Rows whose window has no start, where every time is far above the mode -/

omit hF hρ in
lemma low_tends (hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop) {b : EReal} (hb : b ≠ ⊥) :
    Tendsto (fun p => ch L p ⊥ b) F (𝓝 1) := by
  induction b with
  | bot => exact absurd rfl hb
  | coe b => exact (L.top.comp (hz b)).congr fun p => (ch_bot L p b).symm
  | top => exact tendsto_const_nhds.congr fun p => (ch_all L p).symm

omit hF hρ in
lemma high_tends (hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop) (a : ℝ) :
    Tendsto (fun p => ch L p a ⊤) F (𝓝 0) := by
  have := (L.top.comp (hz a)).const_sub 1
  rw [sub_self] at this
  exact this.congr fun p => (ch_top L p a).symm

omit hF hρ in
/-- A unit found failed in a window without a start adds nothing in the limit. -/
lemma found_row (hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop) {row : LineRow} (h : Wide row) (hl : row.l = ⊥)
    (hs : startOf row = ⊥) : Tendsto (fun p => value L p row) F (𝓝 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hlr, h⟩ := h
  cases seen with
  | «at» y => exact absurd hs (by simp [startOf])
  | within a b =>
    obtain ⟨-, h2, -, -⟩ := h
    simp only [startOf] at hs hl
    subst hs hl
    have := (((low_tends (L := L) hz h2.ne').log one_ne_zero).sub ((low_tends (L := L) hz hlr.ne').log one_ne_zero)).const_mul n
    simpa [value] using this

/-- Every other row with such a window falls without end. -/
lemma early_row (hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop) {row : LineRow} (h : Wide row) (hl : row.l = ⊥)
    (hs : startOf row ≠ ⊥) : Tendsto (fun p => value L p row) F atBot := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  simp only at hl hlr h hn
  subst hl
  have den := (low_tends (L := L) hz hlr.ne').log one_ne_zero
  rw [log_one] at den
  -- what is known has a chance, or a density, that tends to 0
  suffices num : Tendsto (fun p => log (match seen with
      | .at y => de L p y
      | .within a b => ch L p a b)) F atBot by
    exact ((num.atBot_add den.neg).const_mul_atBot hn).congr fun p => by cases seen <;> simp [value, sub_eq_add_neg]
  cases seen with
  | «at» y =>
    refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨?_, hF.mono fun p hp => de_pos hp y⟩)
    have up := (((((hρ (y + 1)).abs.const_add 1).div_const 1).mul_const (exp 1)).mul (high_tends (L := L) hz y))
    rw [mul_zero] at up
    refine squeeze_zero' (hF.mono fun p hp => (de_pos hp y).le) ?_ up
    filter_upwards [hF] with p hp
    refine (de_after hp one_pos).trans (mul_le_mul_of_nonneg_left (ch_mono hp le_rfl le_top) (by positivity))
  | within a b =>
    obtain ⟨-, h2, -, -⟩ := h
    simp only [startOf] at hs
    lift a to ℝ using ⟨ne_top_of_lt h2, hs⟩
    refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨?_, hF.mono fun p hp => ch_pos hp h2⟩)
    refine squeeze_zero' (hF.mono fun p hp => (ch_pos hp h2).le) ?_ (high_tends (L := L) hz a)
    filter_upwards [hF] with p hp using ch_mono hp le_rfl le_top

/-! ### The falling law: case 2a -/

/-- **Case 2a** of Theorem 1: where the rate tends to `H > 0` at every time, and every time is far above the mode, the log-likelihood tends to `X₊(H)`. -/
lemma falling_tends (hH : 0 < H) (hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop) {rows : List LineRow}
    (h : ∀ row ∈ rows, Wide row) (ha : (LimitLaw.falling H).Allowed rows) :
    Tendsto (ell L rows) F (𝓝 ((LimitLaw.falling H).value rows)) := by
  classical
  refine tendsto_list_sum rows fun row hr => ?_
  split_ifs with hl
  · exact power_row hF hρ (h row hr) hl (Or.inr hH)
  · exact found_row hz (h row hr) (not_not.mp hl) (ha.2 row hr (not_not.mp hl))

lemma bounded_row (hH : 0 < H) (hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop) {row : LineRow} (h : Wide row) :
    ∃ C : ℝ, ∀ᶠ p in F, value L p row ≤ C := by
  by_cases hl : row.l = ⊥
  · by_cases hs : startOf row = ⊥
    · exact ⟨1, (found_row hz h hl hs).eventually (ge_mem_nhds one_pos)⟩
    · exact ⟨1, (early_row hF hρ hz h hl hs).eventually (eventually_le_atBot 1)⟩
  · exact ⟨_, (power_row hF hρ h hl (Or.inr hH)).eventually (ge_mem_nhds (lt_add_one _))⟩

/-- ... and falls without end if a row rules that law out. -/
lemma falling_sinks (hH : 0 < H) (hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop) {rows : List LineRow}
    (h : ∀ row ∈ rows, Wide row) (ha : ¬(LimitLaw.falling H).Allowed rows) : Tendsto (ell L rows) F atBot := by
  refine ell_sinks_of_bounded (fun row hr => bounded_row hF hρ hH hz (h row hr)) ?_
  simp only [LimitLaw.Allowed, hH, true_and] at ha
  push Not at ha
  obtain ⟨row, hr, h1, h2⟩ := ha
  exact ⟨row, hr, early_row hF hρ hz (h row hr) h1 h2⟩

/-! ### The level law: case 2b -/

omit hF hρ in
/-- Bounds of the rows add up. -/
lemma ell_le_sum {rows : List LineRow} {g : LineRow → ℝ} (h : ∀ row ∈ rows, ∀ ε : ℝ, 0 < ε → ∀ᶠ p in F, value L p row ≤ g row + ε) :
    ∀ ε : ℝ, 0 < ε → ∀ᶠ p in F, ell L rows p ≤ (rows.map g).sum + ε := by
  induction rows with
  | nil => intro ε hε; exact Eventually.of_forall fun p => by simpa [ell] using hε.le
  | cons row rows ih =>
    intro ε hε
    filter_upwards [h row List.mem_cons_self (ε / 2) (by positivity), ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) (ε / 2) (by positivity)]
      with p h1 h2
    rw [ell_cons, List.map_cons, List.sum_cons]; linarith

omit hF hρ in
lemma powerTerm_zero {row : LineRow} (h : Wide row) (hl : row.l ≠ ⊥) (hr : row.r ≠ ⊤) : powerTerm 0 row = flatTerm row := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hlr, h⟩ := h
  simp only at hl hr hlr h
  lift l to ℝ using ⟨ne_top_of_lt hlr, hl⟩
  lift r to ℝ using ⟨hr, ne_bot_of_gt hlr⟩
  have hlr := EReal.coe_lt_coe_iff.mp hlr
  cases seen with
  | «at» y => simp [powerTerm, flatTerm, power_zero hlr.le]
  | within a b =>
    obtain ⟨h1, h2, h3, -⟩ := h
    lift a to ℝ using ⟨ne_top_of_lt h2, ne_bot_of_le_ne_bot (EReal.coe_ne_bot l) h1⟩
    lift b to ℝ using ⟨ne_top_of_le_ne_top (EReal.coe_ne_top r) h3, ne_bot_of_gt h2⟩
    simp [powerTerm, flatTerm, power_zero hlr.le, power_zero (EReal.coe_lt_coe_iff.mp h2).le]

omit hF hρ in
/-- A row whose window has two finite ends tends to its share of the length. -/
lemma flat_row (hF : ∀ᶠ p in F, p ∈ half) (hρ : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 0)) {row : LineRow} (h : Wide row) (hl : row.l ≠ ⊥)
    (hr : row.r ≠ ⊤) : Tendsto (fun p => value L p row) F (𝓝 (flatTerm row)) := by
  rw [← powerTerm_zero h hl hr]
  exact power_row hF (by simpa using hρ) h hl (Or.inl hr)

omit hF hρ in
/-- In a window from a number without an end, a row whose range has an end falls without end. -/
lemma open_row (hF : ∀ᶠ p in F, p ∈ half) (hρ : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 0)) {row : LineRow} (h : Wide row) (hl : row.l ≠ ⊥)
    (hr : row.r = ⊤) (he : endOf row ≠ ⊤) : Tendsto (fun p => value L p row) F atBot := by
  have hρ' : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 (-0)) := by simpa using hρ
  refine Tendsto.congr' (hF.mono fun p hp => (value_ratio h hp).symm) ?_
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  simp only at hl hr hlr h hn
  subst hr
  lift l to ℝ using ⟨ne_top_of_lt hlr, hl⟩
  have den : Tendsto (fun p => ch L p l ⊤ / de L p 0) F atTop := by
    rw [tendsto_atTop]
    intro C
    have hM : l < l + (|C| + 1) := by linarith [abs_nonneg C]
    have := ch_tends_coe hF hρ' hM
    rw [power_zero hM.le] at this
    filter_upwards [hF, this.eventually (lt_mem_nhds (show C < l + (|C| + 1) - l by linarith [le_abs_self C]))] with p hp h1
    exact h1.le.trans ((div_le_div_iff_of_pos_right (de_pos hp 0)).mpr (ch_mono hp le_rfl le_top))
  have den := tendsto_neg_atTop_atBot.comp (tendsto_log_atTop.comp den)
  cases seen with
  | «at» y =>
    have num := (de_tends hF hρ' y).log (exp_pos _).ne'
    exact ((num.add_atBot den).const_mul_atBot hn).congr fun p => by simp [Function.comp, sub_eq_add_neg]
  | within a b =>
    obtain ⟨h1, h2, h3, -⟩ := h
    simp only [endOf] at he
    lift a to ℝ using ⟨ne_top_of_lt h2, ne_bot_of_le_ne_bot (EReal.coe_ne_bot l) h1⟩
    have num := (ch_tends hF hρ' h2 (Or.inl he)).log (power_pos h2 (Or.inl he)).ne'
    exact ((num.add_atBot den).const_mul_atBot hn).congr fun p => by simp [Function.comp, sub_eq_add_neg]

omit hF hρ in
/-- No legal row is without a window, without a start and without an end. -/
lemma not_all {row : LineRow} (h : Wide row) (hl : row.l = ⊥) (hr : row.r = ⊤) : ¬(startOf row = ⊥ ∧ endOf row = ⊤) := by
  rintro ⟨h1, h2⟩
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, -, h⟩ := h
  cases seen with
  | «at» y => simp [startOf] at h1
  | within a b =>
    simp only [startOf, endOf] at h1 h2 hl hr h
    subst h1 h2 hl hr
    simpa using h.2.2.2

omit hF hρ in
lemma range_of_open {row : LineRow} (h : startOf row = ⊥ ∨ endOf row = ⊤) : ¬Exact row := by
  rintro ⟨y, hy⟩
  simp [startOf, endOf, hy] at h

omit hF hρ in
lemma shares_zero_right (u : ℝ) : shares u 0 = 0 := by
  rcases eq_or_ne u 0 with rfl | hu
  · simp [shares]
  · simp [shares, div_self hu]

omit hF hρ in
lemma shares_zero_left (v : ℝ) : shares 0 v = 0 := by rw [shares_comm, shares_zero_right]

omit hF hρ in
lemma weight_zero {P : LineRow → Prop} {rows : List LineRow} (h : ∀ row ∈ rows, ¬P row) : weight P rows = 0 := by
  unfold weight
  refine List.sum_eq_zero fun x hx => ?_
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
  rw [ite_eq_right (h row hr)]

omit hF hρ in
/-- **Case 2b** of Theorem 1: the rate tends to 0 at every time, and every time is far above the mode. Then the log-likelihood ends no higher than under the
flat law, or falls without end. -/
lemma level_ends (hF : ∀ᶠ p in F, p ∈ half) (hρ : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 0))
    (hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) :
    Tendsto (ell L rows) F atBot ∨ (LimitLaw.flat.Allowed rows ∧ ∀ ε : ℝ, 0 < ε → ∀ᶠ p in F, ell L rows p ≤ LimitLaw.flat.value rows + ε) := by
  classical
  have hρ' : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 (-0)) := by simpa using hρ
  -- a row either falls without end, or stays below its term
  have one : ∀ row ∈ rows, (Tendsto (fun p => value L p row) F atBot ∧ ((row.l = ⊥ ∧ startOf row ≠ ⊥) ∨ (row.l ≠ ⊥ ∧ row.r = ⊤ ∧ endOf row ≠ ⊤))) ∨
      (¬(row.l = ⊥ ∧ startOf row ≠ ⊥) ∧ ¬(row.l ≠ ⊥ ∧ row.r = ⊤ ∧ endOf row ≠ ⊤) ∧
        ∀ ε : ℝ, 0 < ε → ∀ᶠ p in F, value L p row ≤ (if row.l ≠ ⊥ ∧ row.r ≠ ⊤ then flatTerm row else 0) + ε) := fun row hr => by
    by_cases h1 : row.l = ⊥
    · by_cases h2 : startOf row = ⊥
      · refine Or.inr ⟨by tauto, by tauto, fun ε hε => ?_⟩
        rw [ite_eq_right (by tauto), zero_add]
        exact (found_row hz (h row hr) h1 h2).eventually (ge_mem_nhds hε)
      · exact Or.inl ⟨early_row hF hρ' hz (h row hr) h1 h2, Or.inl ⟨h1, h2⟩⟩
    · by_cases h3 : row.r = ⊤
      · by_cases h2 : endOf row = ⊤
        · refine Or.inr ⟨by tauto, by tauto, fun ε hε => ?_⟩
          rw [ite_eq_right (by tauto), zero_add]
          filter_upwards [hF] with p hp
          exact (value_range_nonpos (h row hr) (range_of_open (Or.inr h2)) hp).trans hε.le
        · exact Or.inl ⟨open_row hF hρ (h row hr) h1 h3 h2, Or.inr ⟨h1, h3, h2⟩⟩
      · refine Or.inr ⟨by tauto, by tauto, fun ε hε => ?_⟩
        rw [ite_eq_left (by tauto)]
        exact (flat_row hF hρ (h row hr) h1 h3).eventually (ge_mem_nhds (by linarith))
  by_cases hx : ∃ row ∈ rows, (row.l = ⊥ ∧ startOf row ≠ ⊥) ∨ (row.l ≠ ⊥ ∧ row.r = ⊤ ∧ endOf row ≠ ⊤)
  · left
    refine ell_sinks_of_bounded (fun row hr => ?_) ?_
    · rcases one row hr with h1 | ⟨-, -, h1⟩
      · exact ⟨0, h1.1.eventually (eventually_le_atBot 0)⟩
      · exact ⟨_, h1 1 one_pos⟩
    · obtain ⟨row, hr, h1⟩ := hx
      rcases one row hr with h2 | h2
      · exact ⟨row, hr, h2.1⟩
      · tauto
  · right
    push Not at hx
    refine ⟨fun row hr h1 h2 => ?_, ?_⟩
    · have := hx row hr
      constructor
      · intro hl; exact h1 (this.1 hl)
      · intro hrr
        by_cases hl : row.l = ⊥
        · exact h1 (this.1 hl)
        · exact h2 (this.2 hl hrr)
    · have hR : weight RunningFree rows = 0 := weight_zero fun row hr h1 =>
        not_all (h row hr) h1.1 h1.2.1 ⟨(hx row hr).1 h1.1, h1.2.2⟩
      simp only [LimitLaw.value, hR, shares_zero_right, add_zero]
      refine ell_le_sum fun row hr => ?_
      rcases one row hr with h1 | h1
      · have := hx row hr; exfalso; tauto
      · exact h1.2.2

/-! ### The spread grows: case 1 -/

omit hF hρ in
/-- Each side has its share at best. -/
lemma shares_le {u v w : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (h0 : 0 < w) (h1 : w < 1) : u * log w + v * log (1 - w) ≤ shares u v := by
  rcases hu.eq_or_lt with rfl | hu
  · rw [shares_zero_left, zero_mul, zero_add]
    exact mul_nonpos_of_nonneg_of_nonpos hv (log_nonpos (by linarith) (by linarith))
  rcases hv.eq_or_lt with rfl | hv
  · rw [shares_zero_right, zero_mul, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos hu.le (log_nonpos h0.le h1.le)
  have hs : 0 < u + v := by positivity
  have key : ∀ x t : ℝ, 0 < x → 0 < t → x * log t - x * log (x / (u + v)) ≤ t * (u + v) - x := fun x t hx ht => by
    have := log_le_sub_one_of_pos (show 0 < t / (x / (u + v)) by positivity)
    rw [log_div ht.ne' (by positivity)] at this
    have := mul_le_mul_of_nonneg_left this hx.le
    have e : x * (t / (x / (u + v)) - 1) = t * (u + v) - x := by field_simp
    linarith
  have a := key u w hu h0
  have b := key v (1 - w) hv (by linarith)
  unfold shares; linarith

omit hF hρ in
/-- What a row tends to where the spread grows with the share `w` before the windows. -/
noncomputable def sideTerm (w : ℝ) (row : LineRow) : ℝ :=
  open Classical in
  if row.l ≠ ⊥ ∧ row.r ≠ ⊤ then flatTerm row else (if FoundFree row then row.n else 0) * log w + (if RunningFree row then row.n else 0) * log (1 - w)

omit hF hρ in
lemma sideTerm_sum (w : ℝ) (rows : List LineRow) : open Classical in (rows.map (sideTerm w)).sum =
    (rows.map fun row => if row.l ≠ ⊥ ∧ row.r ≠ ⊤ then flatTerm row else 0).sum + (weight FoundFree rows * log w + weight RunningFree rows * log (1 - w)) := by
  classical
  induction rows with
  | nil => simp [weight]
  | cons row rows ih =>
    simp only [List.map_cons, List.sum_cons, weight] at ih ⊢
    rw [ih, sideTerm]
    by_cases h : row.l ≠ ⊥ ∧ row.r ≠ ⊤
    · have h1 : ¬FoundFree row := fun h' => h.1 h'.1
      have h2 : ¬RunningFree row := fun h' => h.1 h'.1
      simp only [ite_eq_left h, ite_eq_right h1, ite_eq_right h2]; ring
    · simp only [ite_eq_right h]; ring

omit hF hρ in
lemma flat_rates (T : Tame L) {a : ℝ} (hF : ∀ᶠ p in F, p ∈ half) (hle : F ≤ 𝓝 (a, 0)) (y : ℝ) : Tendsto (fun p => rate L p y) F (𝓝 0) := by
  have c : Continuous fun p : ℝ × ℝ => p.2 * (|L.h' (-a)| + (exp |p.2 * y - p.1 - -a| - 1) * (1 + |L.h' (-a)|)) := by fun_prop
  have t := (c.tendsto (a, 0)).mono_left hle
  simp only [zero_mul] at t
  refine squeeze_zero_norm' ?_ t
  filter_upwards [hF] with p hp
  have h0 : 0 < p.2 := hp
  have h1 := T.near (-a) (p.2 * y - p.1)
  rw [rate, norm_mul, norm_eq_abs, norm_eq_abs, abs_of_pos h0]
  refine mul_le_mul_of_nonneg_left ?_ h0.le
  have : |L.h' (p.2 * y - p.1)| ≤ |L.h' (p.2 * y - p.1) - L.h' (-a)| + |L.h' (-a)| := by
    simpa using abs_add_le (L.h' (p.2 * y - p.1) - L.h' (-a)) (L.h' (-a))
  linarith

omit hF hρ in
/-- **Case 1** of Theorem 1, one row: the spread grows, and the share `w` of the law is before the windows. -/
lemma side_row (T : Tame L) {a : ℝ} (hF : ∀ᶠ p in F, p ∈ half) (hle : F ≤ 𝓝 (a, 0)) {row : LineRow} (h : Wide row) :
    (startOf row ≠ ⊥ → endOf row ≠ ⊤ → row.l ≠ ⊥ ∧ row.r ≠ ⊤) → Tendsto (fun p => value L p row) F (𝓝 (sideTerm (L.F (-a)) row)) := by
  classical
  intro hok
  have w0 := L.F_pos (-a)
  have w1 := L.F_lt_one (-a)
  have t : ∀ a' b' : EReal, Tendsto (fun p => ch L p a' b') F (𝓝 (ch L (a, 0) a' b')) := fun a' b' => ((continuous_ch a' b').tendsto _).mono_left hle
  by_cases h2 : row.l ≠ ⊥ ∧ row.r ≠ ⊤
  · rw [sideTerm, ite_eq_left h2]
    exact flat_row hF (flat_rates T hF hle) h h2.1 h2.2
  have hso : startOf row = ⊥ ∨ endOf row = ⊤ := by tauto
  rw [sideTerm, ite_eq_right h2]
  have hnot := fun h1 h2 => not_all h h1 h2
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  simp only at hn hlr h h2
  cases seen with
  | «at» y => exact absurd ⟨y, rfl⟩ (range_of_open hso)
  | within p q =>
    obtain ⟨h3, h4, h5, h6⟩ := h
    simp only [startOf, endOf] at hso hnot
    -- the chance in the limit
    have c0 : ∀ y : ℝ, ch L (a, 0) ⊥ y = L.F (-a) := fun y => by rw [ch_bot]; simp
    have c1 : ∀ y : ℝ, ch L (a, 0) y ⊤ = 1 - L.F (-a) := fun y => by rw [ch_top]; simp
    have c2 := ch_all L ((a, 0) : ℝ × ℝ)
    have fin : ∀ e : EReal, e ≠ ⊥ → e ≠ ⊤ → ∃ y : ℝ, e = y := fun e he he' => ⟨e.toReal, (EReal.coe_toReal he' he).symm⟩
    have go : ch L (a, 0) p q ≠ 0 → ch L (a, 0) l r ≠ 0 →
        Tendsto (fun x => value L x ⟨.within p q, l, r, n⟩) F (𝓝 (n * (log (ch L (a, 0) p q) - log (ch L (a, 0) l r)))) := fun e1 e2 =>
      (((t p q).log e1).sub ((t l r).log e2)).const_mul n
    have w1' : 1 - L.F (-a) ≠ 0 := by linarith
    rcases hso with rfl | rfl
    · -- the range has no start, so nor has the window
      obtain rfl : l = ⊥ := le_bot_iff.mp h3
      have hq : q ≠ ⊤ := by
        rintro rfl
        rcases h6 with h6 | h6
        · exact lt_irrefl _ h6
        · exact not_top_lt h6
      obtain ⟨q, rfl⟩ := fin q h4.ne' hq
      have nr : ¬RunningFree ⟨.within ⊥ q, ⊥, r, n⟩ := fun h' => by simpa [endOf] using h'.2.2
      rcases eq_or_ne r ⊤ with rfl | hr
      · have fr : FoundFree ⟨.within ⊥ q, ⊥, ⊤, n⟩ := ⟨rfl, rfl, rfl⟩
        have := go (by rw [c0]; exact w0.ne') (by rw [c2]; exact one_ne_zero)
        rw [c0, c2, log_one, sub_zero] at this
        simpa [ite_eq_left fr, ite_eq_right nr] using this
      · obtain ⟨r, rfl⟩ := fin r hlr.ne' hr
        have fr : ¬FoundFree ⟨.within ⊥ q, ⊥, r, n⟩ := fun h' => by simpa using h'.2.1
        have := go (by rw [c0]; exact w0.ne') (by rw [c0]; exact w0.ne')
        rw [c0, c0, sub_self, mul_zero] at this
        simpa [ite_eq_right fr, ite_eq_right nr] using this
    · obtain rfl : r = ⊤ := top_le_iff.mp h5
      have hp : p ≠ ⊥ := by
        rintro rfl
        rcases h6 with h6 | h6
        · exact not_lt_bot h6
        · exact lt_irrefl _ h6
      obtain ⟨p, rfl⟩ := fin p hp h4.ne
      have fr : ¬FoundFree ⟨.within p ⊤, l, ⊤, n⟩ := fun h' => by simpa [startOf] using h'.2.2
      rcases eq_or_ne l ⊥ with rfl | hl
      · have nr : RunningFree ⟨.within p ⊤, ⊥, ⊤, n⟩ := ⟨rfl, rfl, rfl⟩
        have := go (by rw [c1]; exact w1') (by rw [c2]; exact one_ne_zero)
        rw [c1, c2, log_one, sub_zero] at this
        simpa [ite_eq_right fr, ite_eq_left nr] using this
      · obtain ⟨l, rfl⟩ := fin l hl hlr.ne
        have nr : ¬RunningFree ⟨.within p ⊤, l, ⊤, n⟩ := fun h' => by simpa using h'.1
        have := go (by rw [c1]; exact w1') (by rw [c1]; exact w1')
        rw [c1, c1, sub_self, mul_zero] at this
        simpa [ite_eq_right fr, ite_eq_right nr] using this

omit hF hρ in
/-- ... and a row that rules the flat law out. -/
lemma side_row_sinks {a : ℝ} (hF : ∀ᶠ p in F, p ∈ half) (hle : F ≤ 𝓝 (a, 0)) {row : LineRow} (h : Wide row)
    (h1 : startOf row ≠ ⊥) (h2 : endOf row ≠ ⊤) (h3 : row.l = ⊥ ∨ row.r = ⊤) : Tendsto (fun p => value L p row) F atBot := by
  have w0 := L.F_pos (-a)
  have w1 := L.F_lt_one (-a)
  have t : ∀ a' b' : EReal, Tendsto (fun p => ch L p a' b') F (𝓝 (ch L (a, 0) a' b')) := fun a' b' => ((continuous_ch a' b').tendsto _).mono_left hle
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  simp only at hn hlr h h3
  have den : ch L (a, 0) l r ≠ 0 := by
    have fin : ∀ e : EReal, e ≠ ⊥ → e ≠ ⊤ → ∃ y : ℝ, e = y := fun e he he' => ⟨e.toReal, (EReal.coe_toReal he' he).symm⟩
    by_cases hl : l = ⊥
    · subst hl
      by_cases hr : r = ⊤
      · subst hr; rw [ch_all]; exact one_ne_zero
      · obtain ⟨r, rfl⟩ := fin r hlr.ne' hr
        rw [ch_bot]; simpa using w0.ne'
    · obtain rfl := h3.resolve_left hl
      obtain ⟨l, rfl⟩ := fin l hl hlr.ne
      rw [ch_top]; simp only [zero_mul, zero_sub]; linarith
  have den := ((t l r).log den).neg
  suffices num : Tendsto (fun p => log (match seen with
      | .at y => de L p y
      | .within a b => ch L p a b)) F atBot by
    exact ((num.atBot_add den).const_mul_atBot hn).congr fun p => by cases seen <;> simp [value, sub_eq_add_neg]
  cases seen with
  | «at» y =>
    refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨?_, hF.mono fun p hp => de_pos hp y⟩)
    have := ((continuous_de (L := L) y).tendsto (a, 0)).mono_left hle
    simpa [de] using this
  | within p q =>
    simp only [startOf, endOf] at h1 h2
    lift p to ℝ using ⟨ne_top_of_lt h.2.1, h1⟩
    lift q to ℝ using ⟨h2, ne_bot_of_gt h.2.1⟩
    refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨?_, hF.mono fun x hx => ch_pos hx h.2.1⟩)
    have := t p q
    rw [ch_coe] at this
    simpa using this

omit hF hρ in
/-- **Case 1** of Theorem 1: the spread grows and `b` of the page tends to a number, so that the law has the share `w` before the windows. The log-likelihood
tends to the terms of the flat law with this share. -/
lemma flat_tends (T : Tame L) {a : ℝ} (hF : ∀ᶠ p in F, p ∈ half) (hle : F ≤ 𝓝 (a, 0)) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row)
    (ha : LimitLaw.flat.Allowed rows) : Tendsto (ell L rows) F (𝓝 ((rows.map (sideTerm (L.F (-a)))).sum)) :=
  tendsto_list_sum rows fun row hr => side_row T hF hle (h row hr) (ha row hr)

omit hF hρ in
lemma flat_sinks (T : Tame L) {a : ℝ} (hF : ∀ᶠ p in F, p ∈ half) (hle : F ≤ 𝓝 (a, 0)) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row)
    (ha : ¬LimitLaw.flat.Allowed rows) : Tendsto (ell L rows) F atBot := by
  refine ell_sinks_of_bounded (fun row hr => ?_) ?_
  · by_cases hx : startOf row ≠ ⊥ → endOf row ≠ ⊤ → row.l ≠ ⊥ ∧ row.r ≠ ⊤
    · exact ⟨_, (side_row T hF hle (h row hr) hx).eventually (ge_mem_nhds (lt_add_one _))⟩
    · push Not at hx
      obtain ⟨h1, h2, h3⟩ := hx
      exact ⟨0, (side_row_sinks hF hle (h row hr) h1 h2 (by tauto)).eventually (eventually_le_atBot 0)⟩
  · simp only [LimitLaw.Allowed] at ha
    push Not at ha
    obtain ⟨row, hr, h1, h2, h3⟩ := ha
    exact ⟨row, hr, side_row_sinks hF hle (h row hr) h1 h2 (by tauto)⟩

omit hF hρ in
/-- With any share the flat law ends no higher than `A` of the page. -/
lemma side_le (w : ℝ) (h0 : 0 < w) (h1 : w < 1) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) :
    (rows.map (sideTerm w)).sum ≤ LimitLaw.flat.value rows := by
  rw [sideTerm_sum]
  exact add_le_add le_rfl (shares_le (weight_nonneg h) (weight_nonneg h) h0 h1)

end Surpyval.WindowedLimits
