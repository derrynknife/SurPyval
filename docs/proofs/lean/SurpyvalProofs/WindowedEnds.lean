import SurpyvalProofs.WindowedLimits

/-!
# Where a member runs off to, and that nothing ends higher than the four laws

The page "Proofs for Fits to Truncated Data" (`docs/proofs/truncated.rst`), the first half of its Theorem 1: cases 2c, 4 and 5, and the six cases put together.

* `steep_sinks`: the density falls faster and faster at every time. Then the log-likelihood falls without end, if some row starts inside its window.
* `gather_sinks`, `gather_touch`: the law gathers at a time `m`. Then it falls without end, or `m` is the one time that explains every row, and it ends no
  higher than `T` of the page.
* `every_end`: along any ultrafilter that leaves every closed and bounded set of the half-plane the log-likelihood falls without end, or ends no higher than
  under one of the laws of `LimitLaw` that the rows do not rule out.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.WindowedEnds

open FirstPageLaw FirstPageExists WindowedLaw WindowedRows WindowedLimits
open FirstPageRows hiding ell

variable {L : Law}

/-! ## What one row can add -/

lemma abs_log_div {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : log (x / y) = log x - log y := log_div hx.ne' hy.ne'

/-- A row whose range starts inside its window, where the density falls from a time `c` before that on. -/
lemma value_start {row : LineRow} (h : Wide row) {p : ℝ × ℝ} (hp : p ∈ half) {s c : ℝ} (hs : startOf row = s) (hc : row.l ≤ c) (hcs : c < s)
    (hr : rate L p c ≤ 0) : value L p row ≤ row.n * (|log (2 / (s - c))| + rate L p c * ((s - c) / 2)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  have hd : 0 < s - c := sub_pos.mpr hcs
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have habs := le_abs_self (log (2 / (s - c)))
  have h0 := abs_nonneg (log (2 / (s - c)))
  have p1 := ch_pos (L := L) hp hlr
  cases seen with
  | «at» y =>
    obtain rfl : y = s := EReal.coe_eq_coe_iff.mp hs
    have h1 := de_fall (L := L) hp hcs hr
    have h2 : ch L p c y ≤ ch L p l r := ch_mono hp hc h.2
    have h3 := log_le_log (de_pos hp y) (h1.trans (mul_le_mul_of_nonneg_left h2 (by positivity)))
    rw [log_mul (by positivity) p1.ne', log_mul (by positivity) (exp_pos _).ne', log_exp] at h3
    linarith
  | within a b =>
    obtain ⟨h4, h5, h6, -⟩ := h
    simp only [startOf] at hs
    subst hs
    have h1 := ch_shift (L := L) hp hcs.le h5.le
    have h2 : ch L p c b ≤ ch L p l r := ch_mono hp hc h6
    have h3 := log_le_log (ch_pos hp h5) (h1.trans (mul_le_mul_of_nonneg_left h2 (exp_pos _).le))
    rw [log_mul (exp_pos _).ne' p1.ne', log_exp] at h3
    have : rate L p c * (s - c) ≤ rate L p c * ((s - c) / 2) := mul_le_mul_of_nonpos_left (by linarith) hr
    linarith

/-- A failure at a known time with some room after it in its window. -/
lemma value_after {row : LineRow} (h : Wide row) {p : ℝ × ℝ} (hp : p ∈ half) {y s : ℝ} (hy : row.seen = .at y) (hs : 0 < s)
    (hr : ((y + s : ℝ) : EReal) ≤ row.r) : value L p row ≤ row.n * (s + |log s| + log (1 + |rate L p (y + s)|)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hlr, h⟩ := h
  simp only at hy
  subst hy
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have p1 := ch_pos (L := L) hp hlr
  have h1 := de_after (L := L) hp (y := y) hs
  have h2 : ch L p y (y + s : ℝ) ≤ ch L p l r := ch_mono hp h.1 hr
  have h3 := log_le_log (de_pos hp y) (h1.trans (mul_le_mul_of_nonneg_left h2 (by positivity)))
  rw [log_mul (by positivity) p1.ne', log_mul (by positivity) (exp_pos _).ne', log_exp, log_div (by positivity) hs.ne'] at h3
  have := neg_abs_le (log s)
  linarith

/-! ## The density falls faster and faster at every time: cases 2c and 5 -/

/-- Beside a number that grows, its log is small. -/
lemma log_small {C D ε : ℝ} (hD : 0 ≤ D) (hε : 0 < ε) : ∀ᶠ x : ℝ in atTop, C + D * log (1 + x) ≤ ε * x := by
  have hd : 0 < ε / (2 * (D + 1)) := by positivity
  filter_upwards [eventually_ge_atTop 0, eventually_ge_atTop ((C + D * (ε / (2 * (D + 1)) - log (ε / (2 * (D + 1))))) / (ε / 2))] with x h0 h1
  rw [div_le_iff₀ (by positivity)] at h1
  have h2 := log_le_sub_one_of_pos (show 0 < ε / (2 * (D + 1)) * (1 + x) by positivity)
  rw [log_mul hd.ne' (by positivity)] at h2
  have h3 := mul_le_mul_of_nonneg_left (show log (1 + x) ≤ ε / (2 * (D + 1)) * (1 + x) - log (ε / (2 * (D + 1))) by linarith) hD
  have h4 : D * (ε / (2 * (D + 1))) ≤ ε / 2 := by
    rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith
  have h5 := mul_le_mul_of_nonneg_right h4 h0
  nlinarith

variable {F : Filter (ℝ × ℝ)}

lemma start_real {row : LineRow} (h : Wide row) (hs : row.l < startOf row) : ∃ s c : ℝ, startOf row = s ∧ row.l ≤ c ∧ c < s := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hlr, h⟩ := h
  have : startOf ⟨seen, l, r, n⟩ ≠ ⊤ := by
    cases seen with
    | «at» y => simp [startOf]
    | within a b => exact ne_top_of_lt h.2.1
  obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hs
  refine ⟨(startOf ⟨seen, l, r, n⟩).toReal, c, (EReal.coe_toReal this (ne_bot_of_gt hs)).symm, h1.le, ?_⟩
  rw [← EReal.coe_lt_coe_iff, EReal.coe_toReal this (ne_bot_of_gt hs)]; exact h2

/-- **Cases 2c and 5** of Theorem 1. The density falls at a rate that grows without end at every time, and the log of the rate at one time is small beside
the rate at another. If some range starts inside its window the log-likelihood falls without end. -/
lemma steep_sinks (hF : ∀ᶠ p in F, p ∈ half) (hρ : ∀ y, Tendsto (fun p => rate L p y) F atBot)
    (hlog : ∀ y y' : ℝ, ∃ C D : ℝ, 0 ≤ D ∧ ∀ᶠ p in F, log (1 + |rate L p y'|) ≤ C + D * log (1 + |rate L p y|)) {rows : List LineRow}
    (h : ∀ row ∈ rows, Wide row) (hx : ∃ row ∈ rows, row.l < startOf row) : Tendsto (ell L rows) F atBot := by
  obtain ⟨row₀, h₀, hx⟩ := hx
  obtain ⟨s, c, hs, hc, hcs⟩ := start_real (h row₀ h₀) hx
  have hS : Tendsto (fun p => -rate L p c) F atTop := tendsto_neg_atBot_atTop.comp (hρ c)
  refine ell_sinks hS (fun row hr ε hε => ?_) ⟨row₀, h₀, row₀.n * ((s - c) / 4), mul_pos (h _ h₀).1 (by linarith), ?_⟩
  · have hn := (h row hr).1
    by_cases he : Exact row
    · obtain ⟨y, hy⟩ := he
      by_cases hl : row.l < startOf row
      · obtain ⟨s', c', hs', hc', hcs'⟩ := start_real (h row hr) hl
        filter_upwards [hF, (hρ c').eventually (eventually_le_atBot 0), hS.eventually (eventually_ge_atTop (row.n * |log (2 / (s' - c'))| / ε))]
          with p hp h1 h2
        refine (value_start (h row hr) hp hs' hc' hcs' h1).trans ?_
        rw [div_le_iff₀ hε] at h2
        have : row.n * (rate L p c' * ((s' - c') / 2)) ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos hn.le (mul_nonpos_of_nonpos_of_nonneg h1 (by linarith))
        linarith
      · have hw := h row hr
        have hyr : (y : EReal) < row.r := by
          have : startOf row = y := by simp [startOf, hy]
          rw [this, not_lt] at hl
          exact hl.trans_lt hw.2.1
        obtain ⟨y', h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hyr
        have h1 : y < y' := EReal.coe_lt_coe_iff.mp h1
        obtain ⟨C, D, hD, h3⟩ := hlog c (y + (y' - y))
        filter_upwards [hF, h3, hS.eventually (log_small (C := (y' - y) + |log (y' - y)| + C) (D := D) (ε := ε / row.n) hD (by positivity)),
          (hρ c).eventually (eventually_le_atBot 0)] with p hp h4 h5 h6
        refine (value_after hw hp hy (sub_pos.mpr h1) (by rw [add_sub_cancel]; exact h2.le)).trans ?_
        rw [abs_of_nonpos h6] at h4
        calc _ ≤ row.n * (ε / row.n * -rate L p c) := mul_le_mul_of_nonneg_left (by linarith) hn.le
          _ = _ := by field_simp
    · filter_upwards [hF, hS.eventually (eventually_ge_atTop 0)] with p hp h1
      exact (value_range_nonpos (h row hr) he hp).trans (mul_nonneg hε.le h1)
  · have hn := (h _ h₀).1
    have hd : 0 < s - c := sub_pos.mpr hcs
    filter_upwards [hF, hS.eventually (eventually_ge_atTop (|log (2 / (s - c))| / ((s - c) / 4))), hS.eventually (eventually_ge_atTop 0)] with p hp h1 h2
    rw [div_le_iff₀ (by positivity)] at h1
    refine (value_start (h _ h₀) hp hs hc hcs (by linarith)).trans ?_
    have : |log (2 / (s - c))| + rate L p c * ((s - c) / 2) ≤ -((s - c) / 4 * -rate L p c) := by linarith
    have := mul_le_mul_of_nonneg_left this hn.le
    linarith

/-! ## The law gathers at a time: case 4 -/

section Gather

variable (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
  (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m))

omit hF hβ in
lemma place_eq {p : ℝ × ℝ} (hp : p ∈ half) (y : ℝ) : p.2 * y - p.1 = p.2 * (y - p.1 / p.2) := by
  have : p.2 ≠ 0 := ne_of_gt hp
  field_simp

include hF hβ hm

lemma place_top {c : ℝ} (hc : m < c) : Tendsto (fun p : ℝ × ℝ => p.2 * c - p.1) F atTop := by
  have := hβ.atTop_mul_pos (sub_pos.mpr hc) (hm.const_sub c)
  exact this.congr' (hF.mono fun p hp => (place_eq hp c).symm)

/-- After `m` the density falls at least at a fixed multiple of `1 / σ`. -/
lemma gather_rate {c : ℝ} (hc : m < c) : ∃ k : ℝ, 0 < k ∧ ∀ᶠ p in F, rate L p c ≤ -(k * p.2) := by
  obtain ⟨w, hw⟩ := L.falls_somewhere
  refine ⟨-L.h' w, by linarith, ?_⟩
  filter_upwards [hF, (place_top hF hβ hm hc).eventually (eventually_ge_atTop w)] with p hp h1
  have := mul_le_mul_of_nonneg_left (L.falls.antitone h1) (le_of_lt hp)
  unfold rate; linarith

/-- The log of the rate at `y` grows at most like the distance from `m`, in spreads. -/
lemma gather_log (T : Tame L) (y : ℝ) {ε : ℝ} (hε : 0 < ε) : ∀ᶠ p in F, log (1 + |rate L p y|) ≤ (|y - m| + ε) * p.2 := by
  have h1 : Tendsto (fun p : ℝ × ℝ => |y - p.1 / p.2|) F (𝓝 |y - m|) := (hm.const_sub y).abs
  filter_upwards [hF, h1.eventually (ge_mem_nhds (show |y - m| < |y - m| + ε / 2 by linarith)),
    hβ.eventually (log_small (C := log (1 + |L.h' 0|)) (D := 1) (ε := ε / 2) zero_le_one (by positivity))] with p hp h2 h3
  have h0 : 0 < p.2 := hp
  have h4 := T.log_le (p.2 * y - p.1)
  rw [place_eq hp y, abs_mul, abs_of_pos h0] at h4
  have h5 : 1 + |rate L p y| ≤ (1 + p.2) * (1 + |L.h' (p.2 * (y - p.1 / p.2))|) := by
    rw [rate, place_eq hp y, abs_mul, abs_of_pos h0]
    nlinarith [abs_nonneg (L.h' (p.2 * (y - p.1 / p.2)))]
  have h6 := log_le_log (by positivity) h5
  rw [log_mul (by positivity) (by positivity)] at h6
  have h7 := mul_le_mul_of_nonneg_left h2 h0.le
  nlinarith

/-- For a law that is soft to the right it is small beside `1 / σ` after `m`. -/
lemma gather_soft (S : SoftRight L) {y : ℝ} (hy : m < y) {ε : ℝ} (hε : 0 < ε) : ∀ᶠ p in F, log (1 + |rate L p y|) ≤ ε * p.2 := by
  have h1 : Tendsto (fun p : ℝ × ℝ => |y - p.1 / p.2|) F (𝓝 |y - m|) := (hm.const_sub y).abs
  obtain ⟨C, hC⟩ := S (ε / 2 / (|y - m| + 1)) (by positivity)
  filter_upwards [hF, h1.eventually (ge_mem_nhds (show |y - m| < |y - m| + 1 by linarith)),
    (place_top hF hβ hm hy).eventually (eventually_ge_atTop 0),
    hβ.eventually (log_small (C := C) (D := 1) (ε := ε / 2) zero_le_one (by positivity))] with p hp h2 h2' h3
  have h0 : 0 < p.2 := hp
  have h4 := hC _ h2'
  rw [place_eq hp y, abs_mul, abs_of_pos h0] at h4
  have h5 : 1 + |rate L p y| ≤ (1 + p.2) * (1 + |L.h' (p.2 * (y - p.1 / p.2))|) := by
    rw [rate, place_eq hp y, abs_mul, abs_of_pos h0]
    nlinarith [abs_nonneg (L.h' (p.2 * (y - p.1 / p.2)))]
  have h6 := log_le_log (by positivity) h5
  rw [log_mul (by positivity) (by positivity)] at h6
  have h7 : ε / 2 / (|y - m| + 1) * (p.2 * |y - p.1 / p.2|) ≤ ε / 2 * p.2 := by
    have := mul_le_mul_of_nonneg_left h2 (show 0 ≤ ε / 2 / (|y - m| + 1) * p.2 by positivity)
    calc _ = ε / 2 / (|y - m| + 1) * p.2 * |y - p.1 / p.2| := by ring
      _ ≤ _ := this
      _ = _ := by field_simp
  linarith

/-- A range that starts inside its window and after `m` loses a fixed multiple of `1 / σ`. -/
lemma gather_loses {row : LineRow} (h : Wide row) (hs : row.l < startOf row) (hsm : (m : EReal) < startOf row) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ p in F, value L p row ≤ -(c * p.2) := by
  obtain ⟨s, c₀, h1, h2, h3⟩ := start_real h hs
  rw [h1] at hsm
  have hsm := EReal.coe_lt_coe_iff.mp hsm
  set c := max c₀ ((m + s) / 2) with hc
  have hcs : c < s := max_lt h3 (by linarith)
  have hmc : m < c := lt_of_lt_of_le (by linarith) (le_max_right _ _)
  have hlc : row.l ≤ c := h2.trans (EReal.coe_le_coe_iff.mpr (le_max_left _ _))
  obtain ⟨k, hk, hr⟩ := gather_rate (L := L) hF hβ hm hmc
  have hn := h.1
  have hd : 0 < s - c := sub_pos.mpr hcs
  refine ⟨row.n * (k * ((s - c) / 4)), by positivity, ?_⟩
  filter_upwards [hF, hr, hβ.eventually (eventually_ge_atTop (|log (2 / (s - c))| / (k * ((s - c) / 4))))] with p hp h4 h5
  have h0 : 0 < p.2 := hp
  rw [div_le_iff₀ (by positivity)] at h5
  have h6 : rate L p c ≤ 0 := h4.trans (by have := mul_pos hk h0; linarith)
  refine (value_start h hp h1 hlc hcs h6).trans ?_
  have h7 := mul_le_mul_of_nonneg_right h4 (show 0 ≤ (s - c) / 2 by positivity)
  have : |log (2 / (s - c))| + rate L p c * ((s - c) / 2) ≤ -(k * ((s - c) / 4) * p.2) := by nlinarith
  have := mul_le_mul_of_nonneg_left this hn.le
  linarith

/-- A failure at a known time at `m`, or after it, gains nothing beside `1 / σ`; if it is after `m` and at the start of its own window, for a law
that is soft to the right. -/
lemma gather_exact_high (T : Tame L) {row : LineRow} (h : Wide row) {y : ℝ} (hy : row.seen = .at y) (hym : m ≤ y) (hyr : (y : EReal) < row.r ∨ m < y)
    (hsoft : SoftRight L ∨ row.l < y ∨ y = m) {ε : ℝ} (hε : 0 < ε) : ∀ᶠ p in F, value L p row ≤ ε * p.2 := by
  have hst : startOf row = y := by simp [startOf, hy]
  have hn := h.1
  have pos : ∀ᶠ p : ℝ × ℝ in F, 0 ≤ ε * p.2 := (hβ.eventually (eventually_ge_atTop 0)).mono fun p hp => mul_nonneg hε.le hp
  by_cases hlose : row.l < y ∧ m < y
  · obtain ⟨c, hc, h1⟩ := gather_loses (L := L) hF hβ hm h (by rw [hst]; exact hlose.1) (by rw [hst]; exact EReal.coe_lt_coe_iff.mpr hlose.2)
    filter_upwards [h1, pos, hβ.eventually (eventually_ge_atTop 0)] with p h2 h3 h4
    have := mul_nonneg hc.le h4
    linarith
  -- some room after `y`
  have hyr' : (y : EReal) < row.r := by
    rcases hyr with h1 | h1
    · exact h1
    · have : ¬row.l < y := fun h' => hlose ⟨h', h1⟩
      exact lt_of_le_of_lt (not_lt.mp this) h.2.1
  obtain ⟨y', h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hyr'
  have h1 : y < y' := EReal.coe_lt_coe_iff.mp h1
  rcases hym.eq_or_lt with rfl | hym
  · -- at `m`: a short stretch
    set s := min (y' - m) (ε / row.n / 4) with hs
    have hs0 : 0 < s := lt_min (by linarith) (by positivity)
    have hs1 : ((m + s : ℝ) : EReal) ≤ row.r := le_trans (EReal.coe_le_coe_iff.mpr (by linarith [min_le_left (y' - m) (ε / row.n / 4)])) h2.le
    filter_upwards [hF, gather_log hF hβ hm T (m + s) (ε := ε / row.n / 4) (by positivity),
      hβ.eventually (eventually_ge_atTop ((s + |log s|) / (ε / row.n / 2)))] with p hp h3 h4
    have h0 : 0 < p.2 := hp
    rw [div_le_iff₀ (by positivity)] at h4
    refine (value_after h hp hy hs0 hs1).trans ?_
    rw [show m + s - m = s by ring, abs_of_pos hs0] at h3
    have h5 := mul_le_mul_of_nonneg_right (min_le_right (y' - m) (ε / row.n / 4)) h0.le
    calc _ ≤ row.n * (ε / row.n * p.2) := mul_le_mul_of_nonneg_left (by linarith) hn.le
      _ = _ := by field_simp
  · have hS : SoftRight L := by
      rcases hsoft with h' | h' | h'
      · exact h'
      · exact absurd ⟨h', hym⟩ hlose
      · exact absurd h' hym.ne'
    filter_upwards [hF, gather_soft hF hβ hm hS (show m < y + (y' - y) by linarith) (ε := ε / row.n / 2) (by positivity),
      hβ.eventually (eventually_ge_atTop ((y' - y + |log (y' - y)|) / (ε / row.n / 2)))] with p hp h3 h4
    rw [div_le_iff₀ (by positivity)] at h4
    refine (value_after h hp hy (sub_pos.mpr h1) (by rw [add_sub_cancel]; exact h2.le)).trans ?_
    calc _ ≤ row.n * (ε / row.n * p.2) := mul_le_mul_of_nonneg_left (by linarith) hn.le
      _ = _ := by field_simp

end Gather

/-- The mirror image of a filter. -/
lemma turned_half_ev (hF : ∀ᶠ p in F, p ∈ half) : ∀ᶠ p in F.map turned, p ∈ half := hF

lemma gather_loses' (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {row : LineRow} (h : Wide row) (hs : endOf row < row.r) (hsm : endOf row < (m : EReal)) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ p in F, value L p row ≤ -(c * p.2) := by
  obtain ⟨c, hc, h1⟩ := gather_loses (L := L.mirror) (F := F.map turned) (m := -m) hF hβ
    (by simpa [Tendsto, Filter.map_map, Function.comp_def, turned, neg_div] using hm.neg) (wide_flip h)
    (by rw [startOf_flip, flip_l]; exact EReal.neg_lt_neg_iff.mpr hs) (by rw [startOf_flip, EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr hsm)
  have h1 : ∀ᶠ p in F, value L.mirror (turned p) row.flip ≤ -(c * (turned p).2) := h1
  exact ⟨c, hc, h1.mono fun p hp => by rwa [value_flip] at hp⟩

lemma gather_exact_low (T : Tame L) (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {row : LineRow} (h : Wide row) {y : ℝ} (hy : row.seen = .at y) (hym : y ≤ m)
    (hyr : row.l < y ∨ y < m) (hsoft : SoftLeft L ∨ (y : EReal) < row.r ∨ y = m) {ε : ℝ} (hε : 0 < ε) : ∀ᶠ p in F, value L p row ≤ ε * p.2 := by
  have h1 := gather_exact_high (L := L.mirror) (F := F.map turned) (m := -m) hF hβ
    (by simpa [Tendsto, Filter.map_map, Function.comp_def, turned, neg_div] using hm.neg) T.mirror (wide_flip h) (y := -y)
    (by simp [LineRow.flip, hy]) (by linarith) (by simpa using hyr)
    (hsoft.imp SoftLeft.mirror (Or.imp (fun h' => by simpa using h') (fun h' => by rw [h']))) hε
  have h1 : ∀ᶠ p in F, value L.mirror (turned p) row.flip ≤ ε * (turned p).2 := h1
  exact h1.mono fun p hp => by rwa [value_flip] at hp

/-- What the law needs where a failure is at the end of its own window, or in the mirror image at its start. -/
def Soft (L : Law) (rows : List LineRow) : Prop :=
  (SoftLeft L ∨ ∀ row ∈ rows, ∀ y, row.seen = .at y → (y : EReal) < row.r) ∧ (SoftRight L ∨ ∀ row ∈ rows, ∀ y, row.seen = .at y → row.l < y)

lemma Soft.mirror {rows : List LineRow} (h : Soft L rows) : Soft L.mirror (rows.map LineRow.flip) := by
  refine ⟨h.2.imp SoftRight.mirror fun h' row hr y hy => ?_, h.1.imp SoftLeft.mirror fun h' row hr y hy => ?_⟩
  all_goals
    obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr
    obtain ⟨seen, l, r, n⟩ := r
    cases seen with
    | within a b => simp [LineRow.flip] at hy
    | «at» x =>
      obtain rfl : -x = y := by simpa [LineRow.flip] using hy
      simpa using h' _ hr' x rfl

/-- **Case 4** of Theorem 1: the law gathers at `m`. If some row starts inside its window after `m`, or ends inside before `m`, the log-likelihood falls
without end. -/
lemma gather_sinks (T : Tame L) (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) (hsoft : Soft L rows)
    (hx : ∃ row ∈ rows, ¬Explained m row) : Tendsto (ell L rows) F atBot := by
  refine ell_sinks hβ (fun row hr ε hε => ?_) ?_
  · by_cases he : Exact row
    · obtain ⟨y, hy⟩ := he
      have hw := h row hr
      have hly : row.l ≤ y ∧ (y : EReal) ≤ row.r := by
        have := hw.2.2; rw [hy] at this; exact this
      rcases lt_trichotomy y m with h1 | h1 | h1
      · exact gather_exact_low T hF hβ hm hw hy h1.le (Or.inr h1) (hsoft.1.imp id fun h' => Or.inl (h' row hr y hy)) hε
      · subst h1
        rcases hly.1.eq_or_lt with h2 | h2
        · exact gather_exact_high hF hβ hm T hw hy le_rfl (Or.inl (h2 ▸ hw.2.1)) (Or.inr (Or.inr rfl)) hε
        · exact gather_exact_low T hF hβ hm hw hy le_rfl (Or.inl h2) (Or.inr (Or.inr rfl)) hε
      · exact gather_exact_high hF hβ hm T hw hy h1.le (Or.inr h1) (hsoft.2.imp id fun h' => Or.inl (h' row hr y hy)) hε
    · filter_upwards [hF, hβ.eventually (eventually_ge_atTop 0)] with p hp h1
      exact (value_range_nonpos (h row hr) he hp).trans (mul_nonneg hε.le h1)
  · obtain ⟨row, hr, hn⟩ := hx
    refine ⟨row, hr, ?_⟩
    rw [Explained, not_and_or] at hn
    push Not at hn
    rcases hn with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact gather_loses hF hβ hm (h row hr) h1 h2
    · exact gather_loses' hF hβ hm (h row hr) h1 h2

/-- The chance to have failed by a time after `m` tends to 1, -/
lemma gather_above (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {r : EReal} (hr : (m : EReal) < r) :
    Tendsto (fun p : ℝ × ℝ => L.Fe (place p.1 p.2 r)) F (𝓝 1) := by
  induction r with
  | bot => exact absurd hr (by simp)
  | coe r => exact L.top.comp (place_top hF hβ hm (EReal.coe_lt_coe_iff.mp hr))
  | top => exact tendsto_const_nhds

/-- ... and by a time before `m` to 0. -/
lemma gather_below (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {l : EReal} (hl : l < m) :
    Tendsto (fun p : ℝ × ℝ => L.Fe (place p.1 p.2 l)) F (𝓝 0) := by
  induction l with
  | top => exact absurd hl (by simp)
  | bot => exact tendsto_const_nhds
  | coe l =>
    have hl := EReal.coe_lt_coe_iff.mp hl
    have t := hβ.atTop_mul_neg (sub_neg.mpr hl) (hm.const_sub l)
    exact L.bot.comp (t.congr' (hF.mono fun p hp => (place_eq hp l).symm))

/-- The chance of a window around `m` tends to 1. -/
lemma gather_window (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {l r : EReal} (hl : l < m) (hr : (m : EReal) < r) : Tendsto (fun p => ch L p l r) F (𝓝 1) := by
  have := (gather_above (L := L) hF hβ hm hr).sub (gather_below (L := L) hF hβ hm hl)
  rwa [sub_zero] at this

/-- **Case 4** of Theorem 1, the other half: `m` is the one time that explains every row, and no row is a failure at a known time. The log-likelihood ends no
higher than `T` of the page. -/
lemma gather_touch (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) (he : ∀ row ∈ rows, ¬Exact row) {ε : ℝ}
    (hε : 0 < ε) : ∀ᶠ p in F, ell L rows p ≤ (LimitLaw.oneTime m).value rows + ε := by
  classical
  -- a row at a time, with the share `w` of the law before `m`
  have key : ∀ rows' : List LineRow, (∀ row ∈ rows', row ∈ rows) → ∀ ε : ℝ, 0 < ε → ∀ᶠ p in F, ell L rows' p ≤
      weight (fun row => endsAt row = m) rows' * log (L.F (p.2 * m - p.1)) + weight (fun row => startsAt row = m) rows' * log (1 - L.F (p.2 * m - p.1)) + ε := by
    intro rows'
    induction rows' with
    | nil => intro _ ε hε; exact Eventually.of_forall fun p => by simpa [WindowedRows.ell, weight] using hε.le
    | cons row rows' ih =>
      intro hsub ε hε
      have hw := h row (hsub row List.mem_cons_self)
      have hx := he row (hsub row List.mem_cons_self)
      have one : ∀ᶠ p in F, value L p row ≤ weight (fun row => endsAt row = m) [row] * log (L.F (p.2 * m - p.1)) +
          weight (fun row => startsAt row = m) [row] * log (1 - L.F (p.2 * m - p.1)) + ε / 2 := by
        obtain ⟨seen, l, r, n⟩ := row
        obtain ⟨hn, hlr, hw'⟩ := id hw
        cases seen with
        | «at» y => exact absurd ⟨y, rfl⟩ hx
        | within a b =>
          obtain ⟨h1, h2, h3, h4⟩ := hw'
          simp only at hn hlr h1 h2 h3 h4
          have dn : l < m → (m : EReal) < r → ∀ᶠ p in F, -(ε / 2) ≤ n * log (ch L p l r) := fun hl hr => by
            have := ((gather_window (L := L) hF hβ hm hl hr).log one_ne_zero).const_mul n
            rw [log_one, mul_zero] at this
            exact this.eventually (le_mem_nhds (by linarith))
          by_cases hb : endsAt ⟨.within a b, l, r, n⟩ = m
          · -- it ends at `m`
            obtain ⟨hbr, e⟩ : b < r ∧ b = m := endsAt_eq_coe.mp hb
            subst e
            have ha : ¬startsAt ⟨.within a m, l, r, n⟩ = m := fun h' => h2.ne (startsAt_eq_coe.mp h').2
            simp only [weight_one (P := fun row => endsAt row = m) hb, weight_none (P := fun row => startsAt row = m) ha, zero_mul, add_zero]
            filter_upwards [hF, dn (h1.trans_lt h2) hbr] with p hp h5
            have h6 : ch L p a m ≤ L.F (p.2 * m - p.1) := by
              rw [← ch_bot]; exact ch_mono hp bot_le le_rfl
            have h7 := mul_le_mul_of_nonneg_left (log_le_log (ch_pos hp h2) h6) hn.le
            simp only [value]; linarith
          simp only [weight_none (P := fun row => endsAt row = m) hb, zero_mul, zero_add]
          by_cases ha : startsAt ⟨.within a b, l, r, n⟩ = m
          · obtain ⟨hal, e⟩ : l < a ∧ a = m := startsAt_eq_coe.mp ha
            subst e
            simp only [weight_one (P := fun row => startsAt row = m) ha]
            filter_upwards [hF, dn hal (h2.trans_le h3)] with p hp h5
            have h6 : ch L p m b ≤ 1 - L.F (p.2 * m - p.1) := by
              rw [← ch_top]; exact ch_mono hp le_rfl le_top
            have h7 := mul_le_mul_of_nonneg_left (log_le_log (ch_pos hp h2) h6) hn.le
            simp only [value]; linarith
          · simp only [weight_none (P := fun row => startsAt row = m) ha, zero_mul, zero_add]
            filter_upwards [hF] with p hp
            exact (value_range_nonpos hw hx hp).trans (by linarith)
      filter_upwards [one, ih (fun r hr => hsub r (List.mem_cons_of_mem _ hr)) (ε / 2) (by positivity)] with p h1 h2
      rw [ell_cons, weight_cons, weight_cons (fun row => startsAt row = m)]
      linarith
  filter_upwards [key rows (fun _ h => h) ε hε] with p hp
  refine hp.trans (add_le_add (shares_le (weight_nonneg h) (weight_nonneg h) (L.F_pos _) (L.F_lt_one _)) le_rfl)

/-! ## The cases together -/

/-- Along `F` the log-likelihood falls without end, or ends no higher than under a law that the rows do not rule out. -/
def Ends (L : Law) (rows : List LineRow) (F : Filter (ℝ × ℝ)) : Prop :=
  Tendsto (ell L rows) F atBot ∨ ∃ w : LimitLaw, w.Allowed rows ∧ ∀ ε : ℝ, 0 < ε → ∀ᶠ p in F, ell L rows p ≤ w.value rows + ε

lemma Ends.mirror {rows : List LineRow} (h : Ends L.mirror (rows.map LineRow.flip) (F.map turned)) : Ends L rows F := by
  rcases h with h | ⟨w, h1, h2⟩
  · left
    have : Tendsto (fun p => ell L.mirror (rows.map LineRow.flip) (turned p)) F atBot := h
    exact this.congr fun p => ell_flip L rows p
  · right
    refine ⟨w.flip, by have := allowed_flip h1; rwa [flip_all] at this, fun ε hε => ?_⟩
    have h3 : ∀ᶠ p in F, ell L.mirror (rows.map LineRow.flip) (turned p) ≤ w.value (rows.map LineRow.flip) + ε := eventually_map.mp (h2 ε hε)
    have e : w.flip.value rows = w.value (rows.map LineRow.flip) := by
      have := limitValue_flip (rows.map LineRow.flip) w
      rwa [flip_all] at this
    filter_upwards [h3] with p hp
    rwa [ell_flip, ← e] at hp

/-- The hypothesis of Theorem 1 on the rows: `s* > e*`, or `s* = e*` and no row is a failure at a known time. -/
def Apart (rows : List LineRow) : Prop :=
  earliestEnd rows < latestStart rows ∨ (latestStart rows = earliestEnd rows ∧ ∀ row ∈ rows, ¬Exact row)

lemma endsAt_ne_bot {row : LineRow} (h : Wide row) : endsAt row ≠ ⊥ := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hlr, h⟩ := h
  simp only [endsAt]
  split_ifs
  · cases seen with
    | «at» y => simp [endOf]
    | within a b => exact ne_bot_of_gt h.2.1
  · simp

lemma startsAt_ne_top {row : LineRow} (h : Wide row) : startsAt row ≠ ⊤ := by
  have := endsAt_ne_bot (wide_flip h)
  rw [endsAt_flip] at this
  exact fun e => this (by rw [e]; rfl)

lemma earliestEnd_ne_bot {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) : earliestEnd rows ≠ ⊥ := by
  rcases earliestEnd_mem rows with e | ⟨row, hr, e⟩
  · rw [e]; simp
  · rw [← e]; exact endsAt_ne_bot (h row hr)

lemma latestStart_ne_top {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) : latestStart rows ≠ ⊤ := by
  rcases latestStart_mem rows with e | ⟨row, hr, e⟩
  · rw [e]; simp
  · rw [← e]; exact startsAt_ne_top (h row hr)

lemma Apart.flip {rows : List LineRow} (h : Apart rows) : Apart (rows.map LineRow.flip) := by
  unfold Apart
  rw [latestStart_flip, earliestEnd_flip]
  refine h.imp EReal.neg_lt_neg_iff.mpr fun ⟨h1, h2⟩ => ⟨by rw [h1], fun row hr => ?_⟩
  obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr
  rw [exact_flip]; exact h2 r hr'

/-- Then some row starts inside its window, -/
lemma Apart.starts {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) (hs : Apart rows) : ∃ row ∈ rows, row.l < startOf row := by
  have e : latestStart rows ≠ ⊥ := by
    have := earliestEnd_ne_bot h
    rcases hs with h1 | h1
    · exact ne_bot_of_gt h1
    · rw [h1.1]; exact this
  obtain ⟨row, hr, e'⟩ := (latestStart_mem rows).resolve_left e
  refine ⟨row, hr, ?_⟩
  by_contra hn
  rw [startsAt, ite_eq_right hn] at e'
  exact e e'.symm

/-- and if `m` explains every row then it is the one time that does, and no row is a failure at a known time. -/
lemma Apart.one_time {rows : List LineRow} (hs : Apart rows) {m : ℝ} (hm : ∀ row ∈ rows, Explained m row) : (LimitLaw.oneTime m).Allowed rows := by
  obtain ⟨h1, h2⟩ := (explained_all_iff m rows).mp hm
  rcases hs with h3 | ⟨h3, h4⟩
  · exact absurd (h1.trans h2) (not_le.mpr h3)
  · exact ⟨le_antisymm h1 (by rw [h3]; exact h2), le_antisymm (by rw [← h3]; exact h1) h2, h4⟩

/-- A law that gathers at `m`: what Theorem 1 says there. -/
lemma gather_ends (T : Tame L) (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) (hsoft : Soft L rows)
    (hs : Apart rows) : Ends L rows F := by
  by_cases hx : ∃ row ∈ rows, ¬Explained m row
  · exact Or.inl (gather_sinks T hF hβ hm h hsoft hx)
  · push Not at hx
    have ha := hs.one_time hx
    exact Or.inr ⟨_, ha, fun ε hε => gather_touch hF hβ hm h ha.2.2 hε⟩

/-- Every age is far above the mode, and the density gathers there: `σ → 0`. -/
lemma left_ends (T : Tame L) (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop)
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F atBot) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) (hs : Apart rows) :
    Tendsto (ell L rows) F atBot := by
  have far : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => y - p.1 / p.2) F atTop := fun y => by
    simpa [sub_eq_add_neg] using tendsto_const_nhds.add_atTop (tendsto_neg_atBot_atTop.comp hm)
  have hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop := fun y =>
    (hβ.atTop_mul_atTop₀ (far y)).congr' (hF.mono fun p hp => (place_eq hp y).symm)
  obtain ⟨w, hw⟩ := L.falls_somewhere
  have steep : ∀ y, ∀ᶠ p in F, rate L p y ≤ -(-L.h' w * p.2) := fun y => by
    filter_upwards [hF, (hz y).eventually (eventually_ge_atTop w)] with p hp h1
    have := mul_le_mul_of_nonneg_left (L.falls.antitone h1) (le_of_lt hp)
    unfold rate; linarith
  refine steep_sinks hF (fun y => tendsto_atBot_mono' F (steep y)
    (tendsto_neg_atTop_atBot.comp (hβ.const_mul_atTop (show 0 < -L.h' w by linarith)))) (fun y y' => ?_) h (hs.starts h)
  obtain ⟨C, hC, hfar⟩ := T.far
  set k := -L.h' w with hk
  have hk0 : 0 < k := by linarith
  refine ⟨log (1 + 1 / k) + C, 1 + C, by linarith, ?_⟩
  filter_upwards [hF, steep y, steep y', (hz y).eventually (eventually_ge_atTop (max w 1)), (hz y).eventually (eventually_ge_atTop (max w 0)),
    (hz y').eventually (eventually_ge_atTop w), (far y).eventually (eventually_ge_atTop |y' - y|), hβ.eventually (eventually_ge_atTop 1)]
    with p hp h1 h2 h3 h4 h5 h6 h7
  have h0 : 0 < p.2 := hp
  set z := p.2 * y - p.1 with hz'
  have z1 : 1 ≤ z := (le_max_right _ _).trans h3
  have zw : w ≤ z := (le_max_left _ _).trans h3
  -- `z'` is at most `2 z`
  have h8 : p.2 * y' - p.1 ≤ 2 * z := by
    have := mul_le_mul_of_nonneg_left (h6.trans' (le_abs_self (y' - y))) h0.le
    rw [← place_eq hp y] at this
    linarith
  have h9 : |rate L p y'| ≤ p.2 * |L.h' (2 * z)| := by
    have a1 := L.falls.antitone h8
    have a2 := L.falls.antitone h5
    rw [rate, abs_mul, abs_of_pos h0, abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]
    exact mul_le_mul_of_nonneg_left (by linarith) h0.le
  have hR : 0 ≤ |rate L p y| := abs_nonneg _
  have h10 : p.2 ≤ |rate L p y| / k := by
    rw [le_div_iff₀ hk0]; linarith [neg_abs_le (rate L p y)]
  have h11 : |L.h' z| ≤ |rate L p y| := by
    rw [rate, abs_mul, abs_of_pos h0]; exact le_mul_of_one_le_left (abs_nonneg _) h7
  have h12 := hfar z (by rwa [abs_of_pos (by linarith)])
  have h13 : log (1 + |rate L p y'|) ≤ log (1 + p.2) + log (1 + |L.h' (2 * z)|) := by
    rw [← log_mul (by positivity) (by positivity)]
    refine log_le_log (by positivity) ?_
    nlinarith [abs_nonneg (L.h' (2 * z))]
  have h14 : log (1 + p.2) ≤ log (1 + 1 / k) + log (1 + |rate L p y|) := by
    rw [← log_mul (by positivity) (by positivity)]
    refine log_le_log (by positivity) ?_
    have : |rate L p y| / k = 1 / k * |rate L p y| := by ring
    have : 0 ≤ 1 / k := by positivity
    nlinarith
  have h15 := mul_le_mul_of_nonneg_left (log_le_log (by positivity) (by linarith : 1 + |L.h' z| ≤ 1 + |rate L p y|)) hC
  linarith

/-- Where every age is far above the mode and `1 / σ` tends to a number, the rate tends to the same number at every time if it does at one. -/
lemma rates_all (T : Tame L) {U : Ultrafilter (ℝ × ℝ)} (hF : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∈ half) {b : ℝ}
    (hb : Tendsto (fun p : ℝ × ℝ => p.2) U (𝓝 b)) (ha : Tendsto (fun p : ℝ × ℝ => p.1) U atBot) {R : ℝ}
    (h0 : Tendsto (fun p => rate L p 0) U (𝓝 R)) (y : ℝ) : Tendsto (fun p => rate L p y) U (𝓝 R) := by
  have hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) U atTop := fun y => by
    simpa [sub_eq_add_neg] using (hb.mul_const y).add_atTop (tendsto_neg_atBot_atTop.comp ha)
  have hb0 : 0 ≤ b := ge_of_tendsto hb (hF.mono fun p hp => le_of_lt hp)
  rcases hb0.eq_or_lt with rfl | hb0
  · have t : Tendsto (fun p : ℝ × ℝ => (exp (p.2 * |y - 0|) - 1) * (p.2 + |rate L p 0|)) U (𝓝 0) := by
      have := (((hb.mul_const |y - 0|).rexp).sub_const 1).mul (hb.add h0.abs)
      simpa using this
    have d := squeeze_zero_norm' (f := fun p => rate L p y - rate L p 0) (hF.mono fun p hp => T.rate_near (le_of_lt hp) 0 y) t
    simpa using d.add h0
  · rcases tendsto_atTop_of_antitone L.falls.antitone with h1 | ⟨l, h1⟩
    · exact absurd (h0.congr fun p => rfl) (not_tendsto_nhds_of_tendsto_atBot (hb.pos_mul_atBot hb0 (h1.comp (hz 0))) R)
    · have e : ∀ y, Tendsto (fun p => rate L p y) U (𝓝 (b * l)) := fun y => hb.mul (h1.comp (hz y))
      rw [tendsto_nhds_unique h0 (e 0)]; exact e y

/-- Every age is far above the mode while `1 / σ` stays bounded. -/
lemma far_ends (T : Tame L) {U : Ultrafilter (ℝ × ℝ)} (hF : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∈ half) {b : ℝ}
    (hb : Tendsto (fun p : ℝ × ℝ => p.2) U (𝓝 b)) (ha : Tendsto (fun p : ℝ × ℝ => p.1) U atBot) {rows : List LineRow}
    (h : ∀ row ∈ rows, Wide row) (hs : Apart rows) : Ends L rows U := by
  have hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) U atTop := fun y => by
    simpa [sub_eq_add_neg] using (hb.mul_const y).add_atTop (tendsto_neg_atBot_atTop.comp ha)
  have hb0 : 0 ≤ b := ge_of_tendsto hb (hF.mono fun p hp => le_of_lt hp)
  obtain ⟨w, hw⟩ := L.falls_somewhere
  have neg : ∀ y, ∀ᶠ p in (U : Filter (ℝ × ℝ)), rate L p y ≤ 0 := fun y => by
    filter_upwards [hF, (hz y).eventually (eventually_ge_atTop w)] with p hp h1
    exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt hp) ((L.falls.antitone h1).trans hw.le)
  have bound : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p.2 ≤ b + 1 := hb.eventually (ge_mem_nhds (by linarith))
  obtain ⟨R, -, hR⟩ := isCompact_univ.ultrafilter_le_nhds (U.map fun p => ((rate L p 0 : ℝ) : EReal)) (by simp)
  have hR : Tendsto (fun p => ((rate L p 0 : ℝ) : EReal)) U (𝓝 R) := hR
  have hR0 : R ≤ 0 := le_of_tendsto hR ((neg 0).mono fun p hp => by exact_mod_cast hp)
  induction R with
  | top => exact absurd hR0 (by simp)
  | bot =>
    -- the rate grows without end, at one time and so at every time
    left
    have h0 : Tendsto (fun p => rate L p 0) U atBot := EReal.tendsto_coe_nhds_bot_iff.mp hR
    have near : ∀ y y' : ℝ, ∀ᶠ p in (U : Filter (ℝ × ℝ)), |rate L p y'| ≤ exp ((b + 1) * |y' - y|) * (b + 1 + |rate L p y|) := fun y y' => by
      filter_upwards [hF, bound] with p hp h1
      have h2 : 0 < p.2 := hp
      have h3 := T.rate_near h2.le y y'
      have h4 : exp (p.2 * |y' - y|) ≤ exp ((b + 1) * |y' - y|) := exp_le_exp.mpr (mul_le_mul_of_nonneg_right h1 (abs_nonneg _))
      have h5 : |rate L p y'| ≤ |rate L p y' - rate L p y| + |rate L p y| := by simpa using abs_add_le (rate L p y' - rate L p y) (rate L p y)
      have h6 := abs_nonneg (rate L p y)
      have h7 := one_le_exp (show 0 ≤ p.2 * |y' - y| by positivity)
      calc _ ≤ exp (p.2 * |y' - y|) * (p.2 + |rate L p y|) := by linarith
        _ ≤ _ := mul_le_mul h4 (by linarith) (by positivity) (exp_pos _).le
    refine steep_sinks hF (fun y => ?_) (fun y y' => ?_) h (hs.starts h)
    · have t : Tendsto (fun p => b + 1 - |rate L p 0| / exp ((b + 1) * |0 - y|)) U atBot := by
        have := (tendsto_abs_atBot_atTop.comp h0).atTop_div_const (exp_pos ((b + 1) * |0 - y|))
        simpa [sub_eq_add_neg, Function.comp_def] using tendsto_const_nhds.add_atBot (tendsto_neg_atTop_atBot.comp this)
      refine tendsto_atBot_mono' _ ?_ t
      filter_upwards [near y 0, neg y] with p h1 h2
      have : |rate L p 0| / exp ((b + 1) * |0 - y|) ≤ b + 1 + |rate L p y| := by rw [div_le_iff₀ (exp_pos _), mul_comm]; exact h1
      rw [abs_of_nonpos h2] at this
      linarith
    · set K := exp ((b + 1) * |y' - y|) with hK
      have hK0 : 0 < K := exp_pos _
      refine ⟨log (1 + K * (b + 1) + K), 1, zero_le_one, ?_⟩
      filter_upwards [near y y'] with p h1
      rw [one_mul, ← log_mul (by positivity) (by positivity)]
      refine log_le_log (by positivity) ?_
      have := abs_nonneg (rate L p y)
      have := mul_nonneg (show 0 ≤ K * (b + 1) by positivity) this
      nlinarith
  | coe R =>
    have h0 : Tendsto (fun p => rate L p 0) U (𝓝 R) := EReal.tendsto_coe.mp hR
    have hR0 : R ≤ 0 := by exact_mod_cast hR0
    have all := fun y => rates_all T hF hb ha h0 y
    rcases hR0.eq_or_lt with rfl | hR0
    · rcases level_ends hF all hz h with h1 | ⟨h1, h2⟩
      · exact Or.inl h1
      · exact Or.inr ⟨_, h1, h2⟩
    · have all' : ∀ y, Tendsto (fun p => rate L p y) U (𝓝 (-(-R))) := by simpa using all
      by_cases ha : (LimitLaw.falling (-R)).Allowed rows
      · exact Or.inr ⟨_, ha, fun ε hε => (falling_tends hF all' (by linarith) hz h ha).eventually (ge_mem_nhds (by linarith))⟩
      · exact Or.inl (falling_sinks hF all' (by linarith) hz h ha)

/-- **Theorem 1**, "nothing ends higher": along any ultrafilter that leaves every closed and bounded set of the half-plane the log-likelihood falls without
end, or ends no higher than under a law of the list that the rows do not rule out. What happens where the law gathers at a number is taken as a premise. -/
lemma every_end_of (T : Tame L) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) (hs : Apart rows) {U : Ultrafilter (ℝ × ℝ)}
    (hF : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∈ half) (hK : ∀ K : Set (ℝ × ℝ), K ⊆ half → IsCompact K → ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∉ K)
    (hG : ∀ m : ℝ, Tendsto (fun p : ℝ × ℝ => p.2) U atTop → Tendsto (fun p : ℝ × ℝ => p.1 / p.2) U (𝓝 m) → Ends L rows U) : Ends L rows U := by
  have cpt : ∀ f : ℝ × ℝ → EReal, ∃ x, Tendsto f U (𝓝 x) := fun f => by
    obtain ⟨x, -, hx⟩ := isCompact_univ.ultrafilter_le_nhds (U.map f) (by simp)
    exact ⟨x, hx⟩
  obtain ⟨β, hβ⟩ := cpt fun p => ((p.2 : ℝ) : EReal)
  have hβ0 : 0 ≤ β := ge_of_tendsto hβ (hF.mono fun p hp => EReal.coe_nonneg.mpr (le_of_lt hp))
  have hU' : ∀ᶠ p in ((U.map turned : Ultrafilter (ℝ × ℝ)) : Filter (ℝ × ℝ)), p ∈ half := hF
  have hw' : ∀ row ∈ rows.map LineRow.flip, Wide row := fun row hr => by
    obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr; exact wide_flip (h r hr')
  induction β with
  | bot => exact absurd hβ0 (by simp)
  | top =>
    have hβ := EReal.tendsto_coe_nhds_top_iff.mp hβ
    obtain ⟨m, hm⟩ := cpt fun p => ((p.1 / p.2 : ℝ) : EReal)
    induction m with
    | bot => exact Or.inl (left_ends T hF hβ (EReal.tendsto_coe_nhds_bot_iff.mp hm) h hs)
    | coe m => exact hG m hβ (EReal.tendsto_coe.mp hm)
    | top =>
      have hm := EReal.tendsto_coe_nhds_top_iff.mp hm
      refine Ends.mirror (Or.inl (left_ends T.mirror (F := (U : Filter (ℝ × ℝ)).map turned) hF hβ ?_ hw' hs.flip))
      have := tendsto_neg_atTop_atBot.comp hm
      simpa [Tendsto, Filter.map_map, Function.comp_def, turned, neg_div] using this
  | coe b =>
    have hb := EReal.tendsto_coe.mp hβ
    have hβ0 : 0 ≤ b := EReal.coe_nonneg.mp hβ0
    obtain ⟨α, hα⟩ := cpt fun p => ((p.1 : ℝ) : EReal)
    induction α with
    | bot => exact far_ends T hF hb (EReal.tendsto_coe_nhds_bot_iff.mp hα) h hs
    | top =>
      have hα := EReal.tendsto_coe_nhds_top_iff.mp hα
      refine Ends.mirror ?_
      exact far_ends T.mirror (U := U.map turned) hU' hb (tendsto_neg_atTop_atBot.comp hα) hw' hs.flip
    | coe a =>
      have ha := EReal.tendsto_coe.mp hα
      have hle : (U : Filter (ℝ × ℝ)) ≤ 𝓝 (a, b) := ha.prodMk_nhds hb
      rcases hβ0.eq_or_lt with rfl | hb0
      · by_cases hal : LimitLaw.flat.Allowed rows
        · refine Or.inr ⟨_, hal, fun ε hε => ?_⟩
          have h1 := side_le (L.F (-a)) (L.F_pos _) (L.F_lt_one _) h
          exact (flat_tends T hF hle h hal).eventually (ge_mem_nhds (by linarith))
        · exact Or.inl (flat_sinks T hF hle h hal)
      · -- then it stays near a point of the half-plane
        exfalso
        obtain ⟨K, hK1, hK2, hK3⟩ := local_compact_nhds (isOpen_half.mem_nhds (show ((a, b) : ℝ × ℝ) ∈ half from hb0))
        obtain ⟨p, h1, h2⟩ := ((hK K hK2 hK3).and (hle hK1)).exists
        exact h1 h2

/-- The same with the hypotheses of the page: for a law that is not soft to the left no failure at a known time is at the end of its own window. -/
theorem every_end (T : Tame L) {rows : List LineRow} (h : ∀ row ∈ rows, Wide row) (hs : Apart rows) (hsoft : Soft L rows) {U : Ultrafilter (ℝ × ℝ)}
    (hF : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∈ half) (hK : ∀ K : Set (ℝ × ℝ), K ⊆ half → IsCompact K → ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∉ K) :
    Ends L rows U :=
  every_end_of T h hs hF hK fun _ hβ hm => gather_ends T hF hβ hm h hsoft hs

end Surpyval.WindowedEnds

#print axioms Surpyval.WindowedEnds.every_end
