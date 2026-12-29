import SurpyvalProofs.UniformAnyOneAge
import SurpyvalProofs.UniformAnyFailures

/-!
# The Uniform on failures and units still running, with windows

**Theorem 4** of `docs/proofs/uniform_any.rst`. Units failed at known ages, in any windows, or are still running in windows that do not end, whenever they entered. `first` is the first known age, and `β` (`beta`) the last age that a row speaks of.

* `running_first_best`, `running_first_only`: `a = first` is the best one for every `b`.
* `running_exists`: if some failure has a window that does not end, there is a best answer.
* `running_one_best`: if no unit entered after `first` and no window ends, there is exactly one.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyRunning

open UniformAnyDefinitions UniformAnyLines UniformAnyFailures UniformAnyOneAge

/-- A unit still running at `s`, in a window that does not end. -/
def Running (row : Row) (s : ℝ) : Prop := row.seen = .within (s : WithBot ℝ) ⊤ ∧ row.r = ⊤

/-- Failures at known ages, the first of them at `first`, and units still running; `β` is the greatest of all ages, and above `first`. -/
structure Lives (rows : List Row) (first β : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  kinds : ∀ row ∈ rows, (∃ x, row.seen = .failedAt x ∧ first ≤ x) ∨ ∃ s, Running row s
  at_first : ∃ row ∈ rows, row.seen = .failedAt first
  last : beta rows = β
  lt : first < β
  none_ends : NoneEndsAt rows first

variable {rows : List Row} {first β a b : ℝ}

lemma known_le (h : Lives rows first β) {row : Row} (hrow : row ∈ rows) {x : ℝ} (hx : row.seen = .failedAt x) : x ≤ β := by
  have := beta_le.1 h.last.le row hrow
  rw [begin, hx] at this
  exact EReal.coe_le_coe_iff.1 this

lemma running_le (h : Lives rows first β) {row : Row} (hrow : row ∈ rows) {s : ℝ} (hs : Running row s) : s ≤ β := by
  have := beta_le.1 h.last.le row hrow
  rw [begin, hs.1] at this
  exact EReal.coe_le_coe_iff.1 this

/-- Past the start of its window every unit was seen before `β`. -/
lemma entered_before (h : Lives rows first β) {row : Row} (hrow : row ∈ rows) : row.t < (β : WithBot ℝ) := by
  have hl := h.legal row hrow
  rcases h.kinds row hrow with ⟨x, hx, -⟩ | ⟨s, hs⟩
  · have := known_le h hrow hx
    obtain ⟨seen, t, r, w⟩ := row
    obtain rfl : seen = .failedAt x := hx
    exact hl.2.1.trans_le (WithBot.coe_le_coe.2 this)
  · have := running_le h hrow hs
    obtain ⟨seen, t, r, w⟩ := row
    obtain rfl : seen = .within (s : WithBot ℝ) ⊤ := hs.1
    obtain rfl : r = ⊤ := hs.2
    exact ((hl.2.2.2.2).resolve_right (lt_irrefl _)).trans_le (WithBot.coe_le_coe.2 this)

/-- Every window has a length above 0 in `[a, b]` with `a ≤ first`, `β ≤ b`. -/
lemma window_pos' (h : Lives rows first β) {row : Row} (hrow : row ∈ rows) (ha : a ≤ first) (hb : β ≤ b) : 0 < len a b row.t row.r := by
  have hent := entered_before h hrow
  have hl := h.legal row hrow
  have hne := h.none_ends row hrow
  have hab : a < b := by linarith [h.lt]
  rcases h.kinds row hrow with ⟨x, hx, hx1⟩ | ⟨s, hs⟩
  · have hx2 := known_le h hrow hx
    obtain ⟨seen, t, r, w⟩ := row
    obtain rfl : seen = .failedAt x := hx
    refine len_pos_of_known hab hl.2.1 hl.2.2 (ha.trans hx1) (hx2.trans hb) ?_
    rcases (ha.trans hx1).lt_or_eq with h1 | h1
    · exact Or.inl h1
    · obtain rfl : x = first := le_antisymm (h1 ▸ ha) hx1
      exact Or.inr (hne rfl)
  · rw [hs.2, len_pos_iff]
    exact (lower_lt_of_after (x := β) hent (by linarith [h.lt])).trans_le hb

lemma share_known (h : Lives rows first β) {row : Row} (hrow : row ∈ rows) {x : ℝ} (hx : row.seen = .failedAt x) (hx1 : first ≤ x) (ha : a ≤ first) (hb : β ≤ b) :
    row.share a b = 1 / len a b row.t row.r := by
  have hx2 := known_le h hrow hx
  obtain ⟨seen, t, r, w⟩ := row
  obtain rfl : seen = .failedAt x := hx
  exact share_failedAt (by linarith [h.lt]) ⟨ha.trans hx1, hx2.trans hb⟩

lemma share_run (hab : a < b) {row : Row} {s : ℝ} (hs : Running row s) : row.share a b = len a b (s : WithBot ℝ) ⊤ / len a b row.t ⊤ := by
  obtain ⟨seen, t, r, w⟩ := row
  obtain rfl : seen = .within (s : WithBot ℝ) ⊤ := hs.1
  obtain rfl : r = ⊤ := hs.2
  exact share_within hab

/-- Every row is as likely or likelier with `a` moved up to `first`. -/
lemma share_up (h : Lives rows first β) {row : Row} (hrow : row ∈ rows) (ha : a ≤ first) (hb : β ≤ b) : row.share a b ≤ row.share first b := by
  have w1 := window_pos' h hrow ha hb
  have w2 := window_pos' h hrow le_rfl hb
  rcases h.kinds row hrow with ⟨x, hx, hx1⟩ | ⟨s, hs⟩
  · rw [share_known h hrow hx hx1 ha hb, share_known h hrow hx hx1 le_rfl hb]
    exact one_div_le_one_div_of_le w2 (len_anti ha le_rfl _ _)
  · have hfb : first < b := by linarith [h.lt]
    rw [share_run (by linarith) hs, share_run hfb hs]
    rw [hs.2] at w1 w2
    rcases le_total s first with h1 | h1
    · have : len first b (s : WithBot ℝ) ⊤ = len first b row.t ⊤ := by
        have e1 : lower first (s : WithBot ℝ) = first := max_eq_left h1
        have e2 : lower first row.t = first := by
          have hl := (h.legal row hrow).2
          rw [hs.1] at hl
          refine le_antisymm ?_ (le_lower _ _)
          exact (lower_mono_right first hl.1).trans e1.le
        rw [len, len, e1, e2]
      rw [this, div_self w2.ne']
      have hl := (h.legal row hrow).2
      rw [hs.1] at hl
      exact div_le_one_of_le₀ (len_mono hl.1 le_rfl) w1.le
    · have : len first b (s : WithBot ℝ) ⊤ = len a b (s : WithBot ℝ) ⊤ := by
        have e1 : lower first (s : WithBot ℝ) = s := max_eq_right h1
        have e2 : lower a (s : WithBot ℝ) = s := max_eq_right (ha.trans h1)
        rw [len, len, e1, e2]
      rw [this]
      exact div_le_div_of_nonneg_left (len_nonneg _ _ _ _) w2 (len_anti ha le_rfl _ _)

/-- A law that leaves out the first failure, or ends before `β`, has the likelihood 0. -/
lemma lik_out (h : Lives rows first β) (hn : ¬(a ≤ first ∧ β ≤ b)) : lik rows a b = 0 := by
  refine lik_eq_zero h.legal fun hp => hn ⟨?_, ?_⟩
  · obtain ⟨row, hrow, hx⟩ := h.at_first
    have := hp row hrow
    rw [Row.Possible, hx] at this
    exact this.1
  · have := (ends_of_possible hp).2
    rw [h.last] at this
    exact EReal.coe_le_coe_iff.1 this

lemma prod_le {f g : Row → ℝ} {l : List Row} (h0 : ∀ row ∈ l, 0 ≤ f row) (h : ∀ row ∈ l, f row ≤ g row) : (l.map f).prod ≤ (l.map g).prod := by
  induction l with
  | nil => simp
  | cons q l ih =>
    simp only [List.map_cons, List.prod_cons]
    have h1 := h0 q (by simp)
    have h2 := h q (by simp)
    refine mul_le_mul h2 (ih (fun r hr => h0 r (by simp [hr])) fun r hr => h r (by simp [hr])) ?_ (h1.trans h2)
    exact List.prod_nonneg (by simpa using fun r hr => h0 r (by simp [hr]))

/-- **Theorem 4** of uniform_any.rst, the best `a`. For failures and units still running, whenever they entered, `a = first` is as good as any other `a`, at every `b`. -/
theorem running_first_best (h : Lives rows first β) (hab : a < b) (hb : first < b) : lik rows a b ≤ lik rows first b := by
  by_cases hn : a ≤ first ∧ β ≤ b
  · exact prod_le (fun row _ => rpow_nonneg (share_nonneg hab row) _) fun row hrow =>
      rpow_le_rpow (share_nonneg hab row) (share_up h hrow hn.1 hn.2) (h.legal row hrow).1.le
  · rw [lik_out h hn]; exact lik_nonneg hb

lemma share_pos_of {a b : ℝ} (hl : ∀ row ∈ rows, row.Legal) (hab : a < b) (h : 0 < lik rows a b) : ∀ row ∈ rows, 0 < row.share a b := by
  intro row hrow
  refine (share_nonneg hab row).lt_of_ne fun h2 => h.ne' ?_
  exact List.prod_eq_zero (List.mem_map.2 ⟨row, hrow, by rw [← h2, zero_rpow (hl row hrow).1.ne']⟩)

/-- **Theorem 4** of uniform_any.rst, the best `a` is this one only. At a `b` at which the data are possible, any other `a` is worse. -/
theorem running_first_only (h : Lives rows first β) (hab : a < b) (hne : a ≠ first) (hpos : 0 < lik rows first b) (hb : first < b) : lik rows a b < lik rows first b := by
  by_cases hn : a ≤ first ∧ β ≤ b
  · have ha : a < first := lt_of_le_of_ne hn.1 hne
    rcases (lik_nonneg (rows := rows) hab).lt_or_eq with h0 | h0
    swap
    · rw [← h0]; exact hpos
    have r1 := share_pos_of h.legal hab h0
    have r2 := share_pos_of h.legal hb hpos
    rw [← log_lt_log_iff h0 hpos, (log_lik_share r1).2, (log_lik_share r2).2]
    obtain ⟨row, hrow, hx⟩ := h.at_first
    refine List.sum_lt_sum _ _ (fun q hq => mul_le_mul_of_nonneg_left (log_le_log (r1 q hq) (share_up h hq hn.1 hn.2)) (h.legal q hq).1.le)
      ⟨row, hrow, mul_lt_mul_of_pos_left (log_lt_log (r1 row hrow) ?_) (h.legal row hrow).1⟩
    rw [share_known h hrow hx le_rfl hn.1 hn.2, share_known h hrow hx le_rfl le_rfl hn.2]
    refine one_div_lt_one_div_of_lt (window_pos' h hrow le_rfl hn.2) ?_
    have hl := (h.legal row hrow).2
    rw [hx] at hl
    have h1 : lower a row.t < first := lower_lt_of_after hl.1 ha
    have h2 : lower first row.t = first := le_antisymm (lower_le_of_after hl.1 le_rfl) (le_lower _ _)
    have h3 : first ≤ upper b row.r := le_upper_of_by hl.2 hb.le
    rw [len_eq (by rw [h2]; exact h3), len_eq (by linarith), h2]
    linarith
  · rw [lik_out h hn]; exact hpos

/-! ## A best answer exists -/

lemma len_continuous (a : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : Continuous fun b => len a b s e := by
  have : Continuous fun b => upper b e := by
    induction e with
    | top => exact continuous_id
    | coe e => exact continuous_id.min continuous_const
  exact continuous_const.max (this.sub continuous_const)

lemma lik_continuousOn (h : Lives rows first β) : ContinuousOn (fun b => lik rows first b) (Ici β) := by
  have : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → ContinuousOn (fun b => (l.map fun row => row.share first b ^ row.w).prod) (Ici β) := by
    intro l
    induction l with
    | nil => intro _; simpa using continuousOn_const
    | cons row l ih =>
      intro hsub
      simp only [List.map_cons, List.prod_cons]
      refine ContinuousOn.mul ?_ (ih fun q hq => hsub q (by simp [hq]))
      have hrow := hsub row (by simp)
      refine ContinuousOn.rpow_const ?_ fun _ _ => Or.inr (h.legal row hrow).1.le
      rcases h.kinds row hrow with ⟨x, hx, hx1⟩ | ⟨s, hs⟩
      · refine ContinuousOn.congr (f := fun b => 1 / len first b row.t row.r) ?_ fun b hb => share_known h hrow hx hx1 le_rfl hb
        exact continuousOn_const.div (len_continuous _ _ _).continuousOn fun b hb => (window_pos' h hrow le_rfl hb).ne'
      · refine ContinuousOn.congr (f := fun b => len first b (s : WithBot ℝ) ⊤ / len first b row.t row.r) ?_ fun b hb => ?_
        · exact (len_continuous _ _ _).continuousOn.div (len_continuous _ _ _).continuousOn fun b hb => (window_pos' h hrow le_rfl hb).ne'
        · have hb' : β ≤ b := hb
          rw [share_run (by linarith [h.lt]) hs, hs.2]
  exact this rows fun _ h => h

/-- The data are possible at `b` beyond `β`. -/
lemma possible_beyond (h : Lives rows first β) (hb : β < b) : 0 < lik rows first b := by
  have hfb : first < b := h.lt.trans hb
  refine List.prod_pos fun z hz => ?_
  obtain ⟨row, hrow, rfl⟩ := List.mem_map.1 hz
  refine rpow_pos_of_pos ?_ _
  have w := window_pos' h hrow le_rfl hb.le
  rcases h.kinds row hrow with ⟨x, hx, hx1⟩ | ⟨s, hs⟩
  · rw [share_known h hrow hx hx1 le_rfl hb.le]; exact one_div_pos.2 w
  · rw [share_run hfb hs]
    rw [hs.2] at w
    refine div_pos (len_pos_iff.2 (max_lt hfb ((running_le h hrow hs).trans_lt hb))) w

/-- Every row is bounded, for all `b` from `β` on. -/
lemma share_le_bound (h : Lives rows first β) {row : Row} (hrow : row ∈ rows) (hb : β ≤ b) : row.share first b ≤ max 1 (1 / len first β row.t row.r) := by
  rcases h.kinds row hrow with ⟨x, hx, hx1⟩ | ⟨s, hs⟩
  · rw [share_known h hrow hx hx1 le_rfl hb]
    exact (one_div_le_one_div_of_le (window_pos' h hrow le_rfl le_rfl) (len_anti le_rfl hb _ _)).trans (le_max_right _ _)
  · have w := window_pos' h hrow le_rfl hb
    have hl := (h.legal row hrow).2
    rw [hs.1] at hl
    rw [hs.2] at w
    rw [share_run (by linarith [h.lt]) hs]
    exact (div_le_one_of_le₀ (len_mono hl.1 le_rfl) w.le).trans (le_max_left _ _)

/-- **Theorem 4** of uniform_any.rst, existence. If some failure has a window that does not end, there is a best answer. -/
theorem running_exists (h : Lives rows first β) (hopen : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∧ row.r = ⊤) : ∃ b, IsBest rows first b := by
  obtain ⟨row, hrow, ⟨x, hx⟩, hr⟩ := hopen
  have hx1 : first ≤ x := by
    rcases h.kinds row hrow with ⟨y, hy, hy1⟩ | ⟨s, hs⟩
    · rw [hx] at hy; rw [Seen.failedAt.inj hy]; exact hy1
    · exact absurd (hx.symm.trans hs.1) (by simp)
  have hw0 := (h.legal row hrow).1
  obtain ⟨l1, l2, hsplit⟩ := List.append_of_mem hrow
  have hsub : ∀ q ∈ l1 ++ l2, q ∈ rows := by
    intro q hq; rw [hsplit]; simp only [List.mem_append, List.mem_cons] at hq ⊢; tauto
  set K := ((l1 ++ l2).map fun q : Row => max 1 (1 / len first β q.t q.r) ^ q.w).prod with hK
  have Kpos : 0 < K := List.prod_pos fun z hz => by
    obtain ⟨q, -, rfl⟩ := List.mem_map.1 hz
    exact rpow_pos_of_pos (lt_max_of_lt_left one_pos) _
  -- the likelihood is at most `K / (b - c) ^ w`, with `c` the entry of that failure
  set c := lower first row.t with hc
  have bound : ∀ b, β ≤ b → lik rows first b ≤ K * (1 / (b - c)) ^ row.w := by
    intro b hb
    have hfb : first < b := by linarith [h.lt]
    have e : lik rows first b = ((l1 ++ l2).map fun q => q.share first b ^ q.w).prod * row.share first b ^ row.w := by
      rw [lik, hsplit]; simp only [List.map_append, List.map_cons, List.prod_append, List.prod_cons]; ring
    have hcb : c ≤ b := by
      have := lower_lt_of_after (x := β) (entered_before h hrow) h.lt
      exact (this.trans_le hb).le
    have own : row.share first b = 1 / (b - c) := by
      rw [share_known h hrow hx hx1 le_rfl hb, hr, len_eq (show lower first row.t ≤ upper b ⊤ from hcb)]; rfl
    rw [e, own]
    refine mul_le_mul_of_nonneg_right ?_ (rpow_nonneg (one_div_nonneg.2 (sub_nonneg.2 hcb)) _)
    exact prod_le (fun q _ => rpow_nonneg (share_nonneg hfb q) _) fun q hq =>
      rpow_le_rpow (share_nonneg hfb q) (share_le_bound h (hsub q hq) hb) (h.legal q (hsub q hq)).1.le
  -- so it falls to 0
  have lim : Tendsto (fun b => K * (1 / (b - c)) ^ row.w) atTop (𝓝 0) := by
    have h1 : Tendsto (fun b : ℝ => 1 / (b - c)) atTop (𝓝 0) := by
      have := (tendsto_atTop_add_const_right atTop (-c) tendsto_id).inv_tendsto_atTop
      refine this.congr fun b => ?_
      show (b + -c)⁻¹ = 1 / (b - c)
      rw [one_div, sub_eq_add_neg]
    have h2 := (h1.rpow_const (Or.inr hw0.le) (p := row.w)).const_mul K
    rwa [zero_rpow hw0.ne', mul_zero] at h2
  set b0 := β + 1 with hb0
  have pos0 := possible_beyond h (show β < b0 by linarith)
  obtain ⟨B, hB2⟩ := eventually_atTop.1 ((lim.eventually (gt_mem_nhds pos0)).and (eventually_ge_atTop b0))
  have hB1 := hB2 B le_rfl
  obtain ⟨m, hm, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.2 (show β ≤ B by linarith [(hB1).2])) ((lik_continuousOn h).mono Icc_subset_Ici_self)
  have hmb : first < m := by linarith [h.lt, hm.1]
  refine ⟨m, hmb, fun a' b' hab => ?_⟩
  by_cases hn : a' ≤ first ∧ β ≤ b'
  · have hfb' : first < b' := by linarith [h.lt, hn.2]
    refine (running_first_best h hab hfb').trans ?_
    rcases le_total b' B with h1 | h1
    · exact hmax ⟨hn.2, h1⟩
    · refine ((bound b' hn.2).trans (hB2 b' h1).1.le).trans (hmax ⟨by linarith, hB1.2⟩)
  · rw [lik_out h hn]; exact lik_nonneg hmb

/-! ## One only -/

/-- The middle of two values: with every row at least the mean there, and one that differs, the likelihood is higher in the middle. -/
lemma middle_higher {l : List Row} (hw : ∀ row ∈ l, 0 < row.w) {f g m : Row → ℝ} (hf : ∀ row ∈ l, 0 < f row) (hg : ∀ row ∈ l, 0 < g row)
    (hm : ∀ row ∈ l, (f row + g row) / 2 ≤ m row) (hne : ∃ row ∈ l, f row ≠ g row) :
    ((l.map fun row => row.w * log (f row)).sum + (l.map fun row => row.w * log (g row)).sum) / 2 < (l.map fun row => row.w * log (m row)).sum := by
  have e4 : (l.map fun row => row.w * ((log (f row) + log (g row)) / 2)).sum
      = ((l.map fun row => row.w * log (f row)).sum + (l.map fun row => row.w * log (g row)).sum) / 2 := by
    clear * -
    induction l with
    | nil => simp
    | cons r l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  rw [← e4]
  have two : ∀ x y : ℝ, 0 < x → 0 < y → (log x + log y) / 2 ≤ log ((x + y) / 2) ∧ (x ≠ y → (log x + log y) / 2 < log ((x + y) / 2)) := by
    intro x y hx hy
    have e : (x + y) / 2 = 1 / 2 * x + 1 / 2 * y := by ring
    constructor
    · have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) (show (0:ℝ) ≤ 1 / 2 by norm_num) (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
      simp only [smul_eq_mul] at this
      rw [e]; linarith
    · intro hxy
      have := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) hxy (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 1 / 2 by norm_num) (by norm_num)
      simp only [smul_eq_mul] at this
      rw [e]; linarith
  have half : ∀ row ∈ l, 0 < (f row + g row) / 2 := fun row hrow => by linarith [hf row hrow, hg row hrow]
  refine List.sum_lt_sum _ _ (fun row hrow => mul_le_mul_of_nonneg_left ?_ (hw row hrow).le) ?_
  · exact (two _ _ (hf row hrow) (hg row hrow)).1.trans (log_le_log (half row hrow) (hm row hrow))
  · obtain ⟨row, hrow, h1⟩ := hne
    exact ⟨row, hrow, mul_lt_mul_of_pos_left (((two _ _ (hf row hrow) (hg row hrow)).2 h1).trans_le (log_le_log (half row hrow) (hm row hrow))) (hw row hrow)⟩

/-- **Theorem 4** of uniform_any.rst, one only. If no unit entered after the first failure and no window ends, there is exactly one best answer. -/
theorem running_one_best (h : Lives rows first β) (hs : ∀ row ∈ rows, row.t ≤ (first : WithBot ℝ) ∧ row.r = ⊤) : ∃! p : ℝ × ℝ, IsBest rows p.1 p.2 := by
  obtain ⟨row0, hrow0, hx0⟩ := h.at_first
  obtain ⟨m, hm⟩ := running_exists h ⟨row0, hrow0, ⟨first, hx0⟩, (hs row0 hrow0).2⟩
  -- every best answer begins at `first` and ends at `β` or later
  have shape : ∀ a b, IsBest rows a b → a = first ∧ β ≤ b ∧ 0 < lik rows first b := by
    intro a b hB
    have p0 := (possible_beyond h (show β < β + 1 by linarith)).trans_le (hB.2 first (β + 1) (by linarith [h.lt]))
    have hn : a ≤ first ∧ β ≤ b := by
      by_contra hn
      rw [lik_out h hn] at p0; exact lt_irrefl _ p0
    have hfb : first < b := by linarith [h.lt, hn.2]
    have p1 := p0.trans_le (running_first_best h hB.1 hfb)
    refine ⟨?_, hn.2, p1⟩
    by_contra hne
    exact absurd (hB.2 first b hfb) (not_le.2 (running_first_only h hB.1 hne p1 hfb))
  -- a row's share is linear in `z = 1 / (b - first)`
  have line : ∀ row ∈ rows, (∀ b, β ≤ b → row.share first b = 1 / (b - first)) ∨ ∃ c, ∀ b, β ≤ b → row.share first b = 1 - c * (1 / (b - first)) := by
    intro row hrow
    have et : lower first row.t = first := by
      refine le_antisymm ?_ (le_lower _ _)
      exact (lower_mono_right first (hs row hrow).1).trans (max_self first).le
    have wd : ∀ b, β ≤ b → len first b row.t row.r = b - first := by
      intro b hb
      rw [(hs row hrow).2, len, et]; exact max_eq_right (by show 0 ≤ b - first; linarith [h.lt])
    rcases h.kinds row hrow with ⟨x, hx, hx1⟩ | ⟨s, hsr⟩
    · exact Or.inl fun b hb => by rw [share_known h hrow hx hx1 le_rfl hb, wd b hb]
    · refine Or.inr ⟨max first s - first, fun b hb => ?_⟩
      have hfb : first < b := by linarith [h.lt]
      have hd : b - first ≠ 0 := (sub_pos.2 hfb).ne'
      have := wd b hb
      rw [hsr.2] at this
      rw [share_run hfb hsr, this]
      have : len first b (s : WithBot ℝ) ⊤ = b - max first s := max_eq_right (sub_nonneg.2 (max_le hfb.le ((running_le h hrow hsr).trans hb)))
      rw [this]; field_simp; ring
  refine ⟨(first, m), hm, fun q hq => ?_⟩
  obtain ⟨q1, q2, q3⟩ := shape _ _ hq
  obtain ⟨-, m2, m3⟩ := shape _ _ hm
  refine Prod.ext q1 ?_
  by_contra hne
  have hne : q.2 ≠ m := hne
  have hfm : first < m := hm.1
  have hfq : first < q.2 := by linarith [h.lt]
  have dm : 0 < m - first := sub_pos.2 hfm
  have dq : 0 < q.2 - first := sub_pos.2 hfq
  have same : lik rows first q.2 = lik rows first m := le_antisymm (hm.2 _ _ hfq) (by have := hq.2 _ _ hfm; rwa [q1] at this)
  -- the law whose `z` is half way
  set z := (1 / (m - first) + 1 / (q.2 - first)) / 2 with hz
  have z0 : 0 < z := by positivity
  set b := first + 1 / z with hbdef
  have hzb : 1 / (b - first) = z := by rw [hbdef]; field_simp; ring
  have hbβ : β ≤ b := by
    have hd : 0 < β - first := sub_pos.2 h.lt
    have k1 := one_div_le_one_div_of_le hd (sub_le_sub_right m2 first)
    have k2 := one_div_le_one_div_of_le hd (sub_le_sub_right q2 first)
    have k3 : z ≤ 1 / (β - first) := by rw [hz]; linarith
    have := one_div_le_one_div_of_le z0 k3
    rw [one_div_one_div] at this
    linarith
  have hfb : first < b := by linarith [h.lt]
  have rm := share_pos_of h.legal hfm m3
  have rq := share_pos_of h.legal hfq q3
  have key := middle_higher (l := rows) (fun row hrow => (h.legal row hrow).1) (f := fun row => row.share first m) (g := fun row => row.share first q.2)
    (m := fun row => row.share first b) rm rq (fun row hrow => ?_) ?_
  · have rb : ∀ row ∈ rows, 0 < row.share first b := by
      intro row hrow
      have p1 := rm row hrow
      have p2 := rq row hrow
      rcases line row hrow with h1 | ⟨c, h1⟩
      · rw [h1 b hbβ, hzb]; exact z0
      · rw [h1 m m2] at p1
        rw [h1 q.2 q2] at p2
        rw [h1 b hbβ, hzb, hz]; linarith
    rw [← (log_lik_share rm).2, ← (log_lik_share rq).2, ← (log_lik_share rb).2, same] at key
    have := log_le_log (log_lik_share rb).1 (hm.2 _ _ hfb)
    linarith
  · rcases line row hrow with h1 | ⟨c, h1⟩
    · rw [h1 m m2, h1 q.2 q2, h1 b hbβ, hzb]
    · rw [h1 m m2, h1 q.2 q2, h1 b hbβ, hzb, hz]; linarith
  · refine ⟨row0, hrow0, ?_⟩
    rcases line row0 hrow0 with h1 | ⟨c, -⟩
    · rw [h1 m m2, h1 q.2 q2]
      intro h2
      rw [one_div, one_div] at h2
      exact hne (by linarith [inv_injective h2])
    · rw [share_known h hrow0 hx0 le_rfl le_rfl m2, share_known h hrow0 hx0 le_rfl le_rfl q2]
      have et : lower first row0.t = first := le_antisymm ((lower_mono_right first (hs row0 hrow0).1).trans (max_self first).le) (le_lower _ _)
      have wd : ∀ b, β ≤ b → len first b row0.t row0.r = b - first := by
        intro b hb
        rw [(hs row0 hrow0).2, len, et]; exact max_eq_right (by show 0 ≤ b - first; linarith [h.lt])
      rw [wd m m2, wd q.2 q2]
      intro h2
      rw [one_div, one_div] at h2
      exact hne (by linarith [inv_injective h2])

end Surpyval.UniformAnyRunning

#print axioms Surpyval.UniformAnyRunning.running_first_best
#print axioms Surpyval.UniformAnyRunning.running_first_only
#print axioms Surpyval.UniformAnyRunning.running_exists
#print axioms Surpyval.UniformAnyRunning.running_one_best
