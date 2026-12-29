import SurpyvalProofs.UniformAnyDefinitions

/-!
# The Uniform on failures alone

**Theorem 1** of `docs/proofs/uniform_any.rst`. Every unit failed at a known age, `first` is the least of them and `last` the greatest, and `first < last`.

* `failures_best`: no answer is better than `[first, last]`, whatever the windows and weights, if no unit that failed at `first` has a window that ends there.
* `failures_first_only`, `failures_last_only`: the best `a` is this one only; so is the best `b` if some window ends after `last`.
* `failures_level`: if none does, every `b` from `last` on is as good.
* `failures_no_limit`: if a unit that failed at `first` has a window that ends there, the likelihood has no upper limit.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyFailures

open UniformAnyDefinitions

/-- Every row is a failure at a known age, the least of them `first` and the greatest `last`. -/
structure Failures (rows : List Row) (first last : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  known : ∀ row ∈ rows, ∃ x, row.seen = .failedAt x ∧ first ≤ x ∧ x ≤ last
  at_first : ∃ row ∈ rows, row.seen = .failedAt first
  at_last : ∃ row ∈ rows, row.seen = .failedAt last

/-- No unit that failed at `first` has a window that ends there. -/
def NoneEndsAt (rows : List Row) (first : ℝ) : Prop := ∀ row ∈ rows, row.seen = .failedAt first → (first : WithTop ℝ) < row.r

variable {rows : List Row} {first last a b : ℝ}

lemma sum_lt {f g : Row → ℝ} (h : ∀ row ∈ rows, f row ≤ g row) (h' : ∃ row ∈ rows, f row < g row) :
    (rows.map f).sum < (rows.map g).sum := List.sum_lt_sum _ _ h h'

lemma neg_sum_le {f g : Row → ℝ} {l : List Row} (h : ∀ row ∈ l, -f row ≤ g row) : -(l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons q l ih =>
    have h1 := h q (by simp)
    have h2 := ih fun r hr => h r (by simp [hr])
    simp only [List.map_cons, List.sum_cons]
    linarith

lemma possible_iff (h : Failures rows first last) (_hab : a < b) : (∀ row ∈ rows, row.Possible a b) ↔ a ≤ first ∧ last ≤ b := by
  constructor
  · intro hp
    obtain ⟨r1, m1, s1⟩ := h.at_first
    obtain ⟨r2, m2, s2⟩ := h.at_last
    have p1 := hp r1 m1
    have p2 := hp r2 m2
    rw [Row.Possible, s1] at p1
    rw [Row.Possible, s2] at p2
    exact ⟨p1.1, p2.2⟩
  · rintro ⟨h1, h2⟩ row hrow
    obtain ⟨x, sx, hx1, hx2⟩ := h.known row hrow
    rw [Row.Possible, sx]
    exact ⟨h1.trans hx1, hx2.trans h2⟩

lemma clear_of (h : Failures rows first last) (he : NoneEndsAt rows first) (ha : a ≤ first) : ∀ row ∈ rows, row.Clear a := by
  intro row hrow
  obtain ⟨x, sx, hx1, -⟩ := h.known row hrow
  rw [Row.Clear, sx]
  rcases (ha.trans hx1).lt_or_eq with h1 | h1
  · exact Or.inl h1
  · obtain rfl : x = first := le_antisymm (h1 ▸ ha) hx1
    exact Or.inr (he row hrow sx)

/-- What a failure adds falls as `[a, b]` widens. -/
lemma term_le (h : Failures rows first last) (he : NoneEndsAt rows first) (hfl : first < last) (ha : a ≤ first) (hb : last ≤ b) :
    ∀ row ∈ rows, row.term a b ≤ row.term first last := by
  intro row hrow
  obtain ⟨x, sx, -, -⟩ := h.known row hrow
  have hw := window_pos hfl (h.legal row hrow) ((possible_iff h hfl).2 ⟨le_rfl, le_rfl⟩ row hrow) (clear_of h he le_rfl row hrow)
  rw [Row.term, Row.term, sx]
  exact mul_le_mul_of_nonneg_left (neg_le_neg (log_le_log hw (len_anti ha hb _ _))) (h.legal row hrow).1.le

lemma term_lt (h : Failures rows first last) (he : NoneEndsAt rows first) (hfl : first < last) {row : Row} (hrow : row ∈ rows)
    (hlt : len first last row.t row.r < len a b row.t row.r) : row.term a b < row.term first last := by
  obtain ⟨x, sx, -, -⟩ := h.known row hrow
  have hw := window_pos hfl (h.legal row hrow) ((possible_iff h hfl).2 ⟨le_rfl, le_rfl⟩ row hrow) (clear_of h he le_rfl row hrow)
  rw [Row.term, Row.term, sx]
  exact mul_lt_mul_of_pos_left (neg_lt_neg (log_lt_log hw hlt)) (h.legal row hrow).1

/-- **Theorem 1** of uniform_any.rst, the best answer. On failures at known ages no Uniform is better than that from the first failure to the last, whatever the windows and weights. -/
theorem failures_best (h : Failures rows first last) (he : NoneEndsAt rows first) (hfl : first < last) : IsBest rows first last := by
  refine ⟨hfl, fun a b hab => ?_⟩
  have best := uniform_log_lik hfl h.legal ((possible_iff h hfl).2 ⟨le_rfl, le_rfl⟩) (clear_of h he le_rfl)
  by_cases hp : ∀ row ∈ rows, row.Possible a b
  · obtain ⟨ha, hb⟩ := (possible_iff h hab).1 hp
    have here := uniform_log_lik hab h.legal hp (clear_of h he ha)
    rw [← log_le_log_iff here.1 best.1, here.2, best.2]
    exact List.sum_le_sum (term_le h he hfl ha hb)
  · rw [lik_eq_zero h.legal hp]; exact best.1.le

/-- An answer with a term below that of `[first, last]` is worse. -/
lemma worse (h : Failures rows first last) (he : NoneEndsAt rows first) (hfl : first < last) (hab : a < b) (ha : a ≤ first) (hb : last ≤ b)
    (hlt : ∃ row ∈ rows, len first last row.t row.r < len a b row.t row.r) : lik rows a b < lik rows first last := by
  have best := uniform_log_lik hfl h.legal ((possible_iff h hfl).2 ⟨le_rfl, le_rfl⟩) (clear_of h he le_rfl)
  have here := uniform_log_lik hab h.legal ((possible_iff h hab).2 ⟨ha, hb⟩) (clear_of h he ha)
  obtain ⟨row, hrow, hr⟩ := hlt
  rw [← log_lt_log_iff here.1 best.1, here.2, best.2]
  exact sum_lt (term_le h he hfl ha hb) ⟨row, hrow, term_lt h he hfl hrow hr⟩

lemma best_possible (h : Failures rows first last) (he : NoneEndsAt rows first) (hfl : first < last) (hB : IsBest rows a b) : a ≤ first ∧ last ≤ b := by
  by_contra hn
  have h0 := lik_eq_zero h.legal (mt (possible_iff h hB.1).1 hn)
  have := hB.2 first last hfl
  rw [h0] at this
  exact absurd (uniform_log_lik hfl h.legal ((possible_iff h hfl).2 ⟨le_rfl, le_rfl⟩) (clear_of h he le_rfl)).1 (not_lt.2 this)

/-- **Theorem 1** of uniform_any.rst, one `a`. Every best answer begins at the first failure. -/
theorem failures_first_only (h : Failures rows first last) (he : NoneEndsAt rows first) (hfl : first < last) (hB : IsBest rows a b) : a = first := by
  obtain ⟨ha, hb⟩ := best_possible h he hfl hB
  by_contra hne
  have ha' : a < first := lt_of_le_of_ne ha hne
  obtain ⟨row, hrow, sx⟩ := h.at_first
  refine absurd (hB.2 first last hfl) (not_le.2 (worse h he hfl hB.1 ha hb ⟨row, hrow, ?_⟩))
  have hl := (h.legal row hrow).2
  rw [sx] at hl
  have h1 : lower a row.t < first := lower_lt_of_after hl.1 ha'
  have h2 : lower first row.t = first := le_antisymm (lower_le_of_after hl.1 le_rfl) (le_lower _ _)
  have h3 : first ≤ upper last row.r := le_upper_of_by hl.2 hfl.le
  have h4 : upper last row.r ≤ upper b row.r := upper_mono hb _
  rw [len_eq (by rw [h2]; exact h3), len_eq (by linarith), h2]
  linarith

/-- **Theorem 1** of uniform_any.rst, one `b`. If some window ends after the last failure, every best answer ends there. -/
theorem failures_last_only (h : Failures rows first last) (he : NoneEndsAt rows first) (hfl : first < last)
    (hr : ∃ row ∈ rows, (last : WithTop ℝ) < row.r) (hB : IsBest rows a b) : b = last := by
  obtain ⟨ha, hb⟩ := best_possible h he hfl hB
  by_contra hne
  have hb' : last < b := lt_of_le_of_ne hb (Ne.symm hne)
  obtain ⟨row, hrow, hr⟩ := hr
  refine absurd (hB.2 first last hfl) (not_le.2 (worse h he hfl hB.1 ha hb ⟨row, hrow, ?_⟩))
  obtain ⟨x, sx, hx1, hx2⟩ := h.known row hrow
  have hl := (h.legal row hrow).2
  rw [sx] at hl
  have h1 : lower first row.t ≤ last := (lower_le_of_after hl.1 hx1).trans hx2
  have h2 : upper last row.r = last := le_antisymm (upper_le _ _) (le_upper_of_by hr.le le_rfl)
  have h3 : last < upper b row.r := by
    generalize row.r = r at hr
    induction r with
    | top => exact hb'
    | coe r => exact lt_min hb' (WithTop.coe_lt_coe.1 hr)
  have h4 : lower a row.t ≤ lower first row.t := lower_mono ha _
  rw [len_eq (by rw [h2]; exact h1), len_eq (by linarith), h2]
  linarith

/-- **Theorem 1** of uniform_any.rst, many `b`. If no window ends after the last failure, every `b` from there on is as good. -/
theorem failures_level (hr : ∀ row ∈ rows, row.r ≤ (last : WithTop ℝ)) (hfl : first < last) (hb : last ≤ b) (h : Failures rows first last)
    (he : NoneEndsAt rows first) : IsBest rows first b := by
  have hfb : first < b := hfl.trans_le hb
  have same : lik rows first b = lik rows first last := by
    have l1 := uniform_log_lik hfl h.legal ((possible_iff h hfl).2 ⟨le_rfl, le_rfl⟩) (clear_of h he le_rfl)
    have l2 := uniform_log_lik hfb h.legal ((possible_iff h hfb).2 ⟨le_rfl, hb⟩) (clear_of h he le_rfl)
    suffices hs : logLik rows first b = logLik rows first last from log_injOn_pos l2.1 l1.1 ((l2.2.trans hs).trans l1.2.symm)
    unfold logLik
    congr 1
    refine List.map_congr_left fun row hrow => ?_
    obtain ⟨x, sx, -, -⟩ := h.known row hrow
    have hu : upper b row.r = upper last row.r := by
      have := hr row hrow
      generalize row.r = r at this
      induction r with
      | top => exact absurd this (by simp)
      | coe r =>
        have h' : r ≤ last := WithTop.coe_le_coe.1 this
        show min b r = min last r
        rw [min_eq_right (h'.trans hb), min_eq_right h']
    rw [Row.term, Row.term, sx]
    simp only [len, hu]
  exact ⟨hfb, fun a' b' h' => same ▸ (failures_best h he hfl).2 a' b' h'⟩

/-- **Theorem 1** of uniform_any.rst, no upper limit. If a unit that failed at the first age has a window that ends there, the likelihood is above every number. -/
theorem failures_no_limit (h : Failures rows first last) (hfl : first < last) (hr : ∃ row ∈ rows, row.seen = .failedAt first ∧ row.r = (first : WithTop ℝ))
    (M : ℝ) : ∃ a b, a < b ∧ M < lik rows a b := by
  -- on `[a, last]` with `a` a little below `first`: that unit's window has the length `first - a`, and no other is longer than `last - first + 1`
  have hlen : ∀ a, first - 1 ≤ a → a < first → ∀ row ∈ rows, -(row.w * log (last - first + 1)) ≤ row.term a last := by
    intro a ha1 ha2 row hrow
    obtain ⟨x, sx, hx1, hx2⟩ := h.known row hrow
    have hl := (h.legal row hrow).2
    rw [sx] at hl
    have hw : 0 < len a last row.t row.r := len_pos_of_known (by linarith) hl.1 hl.2 (by linarith) hx2 (Or.inl (by linarith))
    rw [Row.term, sx]
    have : len a last row.t row.r ≤ last - first + 1 := by
      refine (len_mono bot_le le_top).trans ?_
      rw [len_whole (by linarith)]; linarith
    have := mul_le_mul_of_nonneg_left (log_le_log hw this) (h.legal row hrow).1.le
    show _ ≤ row.w * -log _
    linarith
  obtain ⟨row, hrow, sx, hre⟩ := hr
  have hw := (h.legal row hrow).1
  have hl := (h.legal row hrow).2
  rw [sx] at hl
  set K := (rows.map fun row => row.w * log (last - first + 1)).sum with hK
  set c := row.w * log (last - first + 1)
  -- that unit's own term
  have own : ∀ a, first - 1 ≤ a → a < first → row.w * -log (first - a) ≤ row.term a last := by
    intro a ha1 ha2
    have hw' : 0 < len a last row.t row.r := len_pos_of_known (by linarith) hl.1 hl.2 (by linarith) hfl.le (Or.inl ha2)
    rw [Row.term, sx]
    refine mul_le_mul_of_nonneg_left (neg_le_neg (log_le_log hw' ?_)) hw.le
    refine max_le (by linarith) ?_
    have h1 : upper last row.r ≤ first := by rw [hre]; exact min_le_right _ _
    have h2 := le_lower a row.t
    linarith
  -- how near `a` must be
  set T := (|log (max M 1)| + K - c + 1) / row.w with hT
  set a := first - min 1 (exp (-T)) with ha
  have hm : 0 < min 1 (exp (-T)) := lt_min one_pos (exp_pos _)
  have ha1 : first - 1 ≤ a := by have := min_le_left 1 (exp (-T)); linarith
  have ha2 : a < first := by linarith
  refine ⟨a, last, by linarith, ?_⟩
  have pos := uniform_log_lik (show a < last by linarith) h.legal ((possible_iff h (by linarith)).2 ⟨ha2.le, le_rfl⟩) (by
    intro q hq
    obtain ⟨x, sq, hx1, -⟩ := h.known q hq
    rw [Row.Clear, sq]; exact Or.inl (by linarith))
  have sumbound : -K + c + row.term a last ≤ logLik rows a last := by
    obtain ⟨l1, l2, rfl⟩ := List.append_of_mem hrow
    have q1 : ∀ l : List Row, (∀ q ∈ l, q ∈ l1 ++ row :: l2) → -(l.map fun row => row.w * log (last - first + 1)).sum ≤ (l.map (Row.term a last)).sum := by
      intro l hsub
      exact neg_sum_le fun q hq => hlen a ha1 ha2 q (hsub q hq)
    have := q1 l1 (by simp +contextual)
    have := q1 l2 (by simp +contextual)
    simp only [hK, logLik, List.map_append, List.sum_append, List.map_cons, List.sum_cons]
    linarith
  have ht : T ≤ -log (first - a) := by
    have : first - a = min 1 (exp (-T)) := by rw [ha]; ring
    rw [this]
    have := log_le_log hm (min_le_right 1 (exp (-T)))
    rw [log_exp] at this; linarith
  have hT' : row.w * T = |log (max M 1)| + K - c + 1 := by rw [hT]; field_simp
  have big : log (max M 1) < log (lik rows a last) := by
    rw [pos.2]
    have := own a ha1 ha2
    have := mul_le_mul_of_nonneg_left ht hw.le
    have := le_abs_self (log (max M 1))
    linarith
  exact (le_max_left M 1).trans_lt ((log_lt_log_iff (by positivity) pos.1).1 big)

end Surpyval.UniformAnyFailures

#print axioms Surpyval.UniformAnyFailures.failures_best
#print axioms Surpyval.UniformAnyFailures.failures_first_only
#print axioms Surpyval.UniformAnyFailures.failures_last_only
#print axioms Surpyval.UniformAnyFailures.failures_level
#print axioms Surpyval.UniformAnyFailures.failures_no_limit
