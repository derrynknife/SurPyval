import SurpyvalProofs.UniformAnyFailures

/-!
# The Uniform with a share that fails

**Theorem 2** of `docs/proofs/uniform_any.rst`: a share `p` of the units fails, by a Uniform on `[a, b]`, and the rest never does (`Uniform.fit(..., lfp=True)`). Units failed at known ages, in any windows, or are still running, with windows that do not end.

* `share_ends`: for every `(a, b, p)` some `p'` makes `(first, last, p')` as good or better, `first` and `last` the least and the greatest age of a failure.
* `share_one_best`: if no unit entered after `first` and no window ends, exactly one `p` makes `(first, last, p)` a best answer of all.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyShare

open UniformAnyDefinitions

/-! ## The law and the likelihood -/

/-- The start `s` moved into `[a, b]`. -/
def clip (a b : ℝ) (s : WithBot ℝ) : ℝ := min b (lower a s)

/-- The share failed by `s`. -/
noncomputable def failed (a b p : ℝ) (s : WithBot ℝ) : ℝ := p * ((clip a b s - a) / (b - a))

/-- The chance of `(s, e]`; without an end it counts those that never fail. -/
noncomputable def chance (a b p : ℝ) (s : WithBot ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1 - failed a b p s
  | (e : ℝ) => failed a b p (e : WithBot ℝ) - failed a b p s

/-- The chance of what is known, given the window. -/
noncomputable def share (a b p : ℝ) (row : Row) : ℝ :=
  (match row.seen with
    | .failedAt x => p * dens a b x
    | .within s e => chance a b p s e) / chance a b p row.t row.r

/-- The likelihood. -/
noncomputable def lik (rows : List Row) (a b p : ℝ) : ℝ := (rows.map fun row => share a b p row ^ row.w).prod

/-- The unit is still running at `s`, in a window that does not end. -/
def Running (row : Row) (s : ℝ) : Prop := row.seen = .within (s : WithBot ℝ) ⊤ ∧ row.r = ⊤

/-- Failures at known ages, the least `first` and the greatest `last`, and units still running. -/
structure Mixed (rows : List Row) (first last : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  kinds : ∀ row ∈ rows, (∃ x, row.seen = .failedAt x ∧ first ≤ x ∧ x ≤ last) ∨ ∃ s, Running row s
  at_first : ∃ row ∈ rows, row.seen = .failedAt first
  at_last : ∃ row ∈ rows, row.seen = .failedAt last

variable {rows : List Row} {first last a b p : ℝ}

/-! ## The age `K` at which the hazard would have no limit -/

lemma clip_ge (hab : a ≤ b) (s : WithBot ℝ) : a ≤ clip a b s := le_min hab (le_lower a s)

lemma clip_le (s : WithBot ℝ) : clip a b s ≤ b := min_le_left _ _

lemma clip_mono {s s' : WithBot ℝ} (h : s ≤ s') : clip a b s ≤ clip a b s' := min_le_min_left _ (lower_mono_right a h)

lemma alive_eq (hab : a < b) (hp : 0 < p) (s : WithBot ℝ) :
    1 - failed a b p s = (a + (b - a) / p - clip a b s) / ((b - a) / p) := by
  have : b - a ≠ 0 := (sub_pos.2 hab).ne'
  unfold failed; field_simp; ring

lemma dens_eq (hp : 0 < p) (hab : a < b) {x : ℝ} (h : a ≤ x ∧ x ≤ b) : p * dens a b x = 1 / ((b - a) / p) := by
  have : b - a ≠ 0 := (sub_pos.2 hab).ne'
  rw [dens, ite_eq_left h]; field_simp

lemma K_ge (hab : a < b) (hp : 0 < p) (hp1 : p ≤ 1) : b ≤ a + (b - a) / p := by
  have := (le_div_iff₀ hp).2 (mul_le_of_le_one_right (sub_pos.2 hab).le hp1)
  linarith

/-- A failure without an end of its window: 1 over what is left up to `K`. -/
lemma share_failed_open (hab : a < b) (hp : 0 < p) {x w : ℝ} {t : WithBot ℝ} (h : a ≤ x ∧ x ≤ b) :
    share a b p ⟨.failedAt x, t, ⊤, w⟩ = 1 / (a + (b - a) / p - clip a b t) := by
  have h1 : (b - a) / p ≠ 0 := (div_pos (sub_pos.2 hab) hp).ne'
  show p * dens a b x / (1 - failed a b p t) = _
  rw [dens_eq hp hab h, alive_eq hab hp, div_div_div_cancel_right₀ h1]

/-- A failure in a window that ends: `p` does not enter. -/
lemma share_failed_shut (hab : a < b) (hp : 0 < p) {x w r : ℝ} {t : WithBot ℝ} (h : a ≤ x ∧ x ≤ b) :
    share a b p ⟨.failedAt x, t, (r : WithTop ℝ), w⟩ = 1 / (clip a b (r : WithBot ℝ) - clip a b t) := by
  have h1 : b - a ≠ 0 := (sub_pos.2 hab).ne'
  show p * dens a b x / (failed a b p (r : WithBot ℝ) - failed a b p t) = _
  have : failed a b p (r : WithBot ℝ) - failed a b p t = (clip a b (r : WithBot ℝ) - clip a b t) / ((b - a) / p) := by
    unfold failed; field_simp; ring
  rw [dens_eq hp hab h, this, div_div_div_cancel_right₀ (div_pos (sub_pos.2 hab) hp).ne']

lemma share_running (hab : a < b) (hp : 0 < p) {s w : ℝ} {t : WithBot ℝ} :
    share a b p ⟨.within (s : WithBot ℝ) ⊤, t, ⊤, w⟩
      = (a + (b - a) / p - clip a b (s : WithBot ℝ)) / (a + (b - a) / p - clip a b t) := by
  show (1 - failed a b p (s : WithBot ℝ)) / (1 - failed a b p t) = _
  rw [alive_eq hab hp, alive_eq hab hp, div_div_div_cancel_right₀ (div_pos (sub_pos.2 hab) hp).ne']

/-- A failure outside `[a, b]` is impossible. -/
lemma share_failed_outside {x w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ} (h : ¬(a ≤ x ∧ x ≤ b)) : share a b p ⟨.failedAt x, t, r, w⟩ = 0 := by
  show p * dens a b x / _ = 0
  rw [dens, ite_eq_right h]; simp

/-! ## Moving the ends to the first and the last failure -/

lemma share_nonneg (hab : a < b) (hp : 0 < p) (hp1 : p ≤ 1) {row : Row} (hl : row.Legal)
    (hk : (∃ x, row.seen = .failedAt x) ∨ ∃ s, Running row s) : 0 ≤ share a b p row := by
  have hK := K_ge hab hp hp1
  obtain ⟨seen, t, r, w⟩ := row
  rcases hk with ⟨x, hx⟩ | ⟨s, hs, hr⟩
  · obtain rfl : seen = .failedAt x := hx
    by_cases h : a ≤ x ∧ x ≤ b
    · induction r with
      | top => rw [share_failed_open hab hp h]; exact one_div_nonneg.2 (by have := clip_le (a := a) (b := b) t; linarith)
      | coe r =>
        rw [share_failed_shut hab hp h]
        have h1 : t ≤ (r : WithBot ℝ) := (hl.2.1.trans_le (WithBot.coe_le_coe.2 (WithTop.coe_le_coe.1 hl.2.2))).le
        exact one_div_nonneg.2 (sub_nonneg.2 (clip_mono h1))
    · rw [share_failed_outside h]
  · obtain rfl : seen = .within (s : WithBot ℝ) ⊤ := hs
    obtain rfl : r = ⊤ := hr
    rw [share_running hab hp]
    have := clip_le (a := a) (b := b) t
    have := clip_le (a := a) (b := b) (s : WithBot ℝ)
    exact div_nonneg (by linarith) (by linarith)

/-- The share `p'` that keeps `K`. -/
noncomputable def newShare (first last a b p : ℝ) : ℝ := (last - first) / (a + (b - a) / p - first)

lemma newShare_spec (hfl : first < last) (hab : a < b) (hp : 0 < p) (hp1 : p ≤ 1) (hb : last ≤ b) :
    0 < newShare first last a b p ∧ newShare first last a b p ≤ 1 ∧
      first + (last - first) / newShare first last a b p = a + (b - a) / p := by
  have hK := K_ge hab hp hp1
  have h1 : 0 < a + (b - a) / p - first := by linarith
  have h2 : 0 < last - first := by linarith
  refine ⟨div_pos h2 h1, (div_le_one h1).2 (by linarith), ?_⟩
  unfold newShare; field_simp; ring

/-- Each row is as likely or likelier with the ends moved in and `K` held. -/
lemma share_le (h : Mixed rows first last) (he : UniformAnyFailures.NoneEndsAt rows first) (hfl : first < last) (hab : a < b) (hp : 0 < p) (hp1 : p ≤ 1)
    (ha : a ≤ first) (hb : last ≤ b) {row : Row} (hrow : row ∈ rows) :
    share a b p row ≤ share first last (newShare first last a b p) row := by
  obtain ⟨n0, n1, nK⟩ := newShare_spec (p := p) hfl hab hp hp1 hb
  have hK := K_ge hab hp hp1
  have hl := h.legal row hrow
  have hk := h.kinds row hrow
  have hend := he row hrow
  obtain ⟨seen, t, r, w⟩ := row
  -- a start before `last` moves up, if at all
  have up : ∀ t : WithBot ℝ, t < (last : WithBot ℝ) → clip a b t ≤ clip first last t := by
    intro t ht
    refine (min_le_right _ _).trans ((lower_mono ha t).trans (le_min ?_ le_rfl))
    exact lower_le_of_after ht hfl.le
  rcases hk with ⟨x, hx, hx1, hx2⟩ | ⟨s, hs, hr⟩
  · obtain rfl : seen = .failedAt x := hx
    have ht : t < (last : WithBot ℝ) := hl.2.1.trans_le (WithBot.coe_le_coe.2 hx2)
    induction r with
    | top =>
      rw [share_failed_open hab hp ⟨ha.trans hx1, hx2.trans hb⟩, share_failed_open hfl n0 ⟨hx1, hx2⟩, nK]
      have h2 : clip first last t < last := (min_le_right _ _).trans_lt (by
        refine lt_of_le_of_ne (lower_le_of_after ht hfl.le) ?_
        exact (lower_lt_of_after ht hfl).ne)
      exact one_div_le_one_div_of_le (by linarith) (by linarith [up t ht])
    | coe r =>
      rw [share_failed_shut hab hp ⟨ha.trans hx1, hx2.trans hb⟩, share_failed_shut hfl n0 ⟨hx1, hx2⟩]
      have hxr : x ≤ r := WithTop.coe_le_coe.1 hl.2.2
      have h1 : clip first last (r : WithBot ℝ) ≤ clip a b (r : WithBot ℝ) := by
        show min last (max first r) ≤ min b (max a r)
        rw [max_eq_right (hx1.trans hxr), max_eq_right (ha.trans (hx1.trans hxr))]
        exact min_le_min_right _ hb
      have h2 : clip first last t < clip first last (r : WithBot ℝ) := by
        have e : clip first last (r : WithBot ℝ) = min last r := by
          show min last (max first r) = _
          rw [max_eq_right (hx1.trans hxr)]
        rw [e]
        rcases hx1.lt_or_eq with h3 | rfl
        · exact ((min_le_right _ _).trans_lt (lower_lt_of_after hl.2.1 h3)).trans_le (le_min hx2 hxr)
        · have h4 : first < r := WithTop.coe_lt_coe.1 (hend rfl)
          exact ((min_le_right _ _).trans (lower_le_of_after hl.2.1 le_rfl)).trans_lt (lt_min hfl h4)
      exact one_div_le_one_div_of_le (sub_pos.2 h2) (sub_le_sub h1 (up t ht))
  · obtain rfl : seen = .within (s : WithBot ℝ) ⊤ := hs
    obtain rfl : r = ⊤ := hr
    have hts : t ≤ (s : WithBot ℝ) := hl.2.1
    rw [share_running hab hp, share_running hfl n0, nK]
    set K := a + (b - a) / p
    have c1 := clip_le (a := a) (b := b) t
    have c2 := clip_mono (a := a) (b := b) hts
    have c3 := clip_mono (a := first) (b := last) hts
    have c4 := clip_le (a := first) (b := last) (s : WithBot ℝ)
    have c5 := clip_le (a := first) (b := last) t
    by_cases h1 : (last : WithBot ℝ) ≤ t
    · -- entered at `last` or later: 1 now
      have e : ∀ u : WithBot ℝ, (last : WithBot ℝ) ≤ u → clip first last u = last := by
        intro u hu
        refine min_eq_left ?_
        induction u with
        | bot => simp at hu
        | coe u => exact (WithBot.coe_le_coe.1 hu).trans (le_max_right _ _)
      rw [e t h1, e _ (h1.trans hts)]
      rcases hb.lt_or_eq with h2 | h2
      · rw [div_self (by linarith)]; exact div_le_one_of_le₀ (by linarith) (by linarith)
      · have h3 : clip a b t = b := by
          refine min_eq_left ?_
          clear * - h1 h2
          induction t with
          | bot => simp at h1
          | coe u => exact h2 ▸ (WithBot.coe_le_coe.1 h1).trans (le_max_right _ _)
        have h4 : clip a b (s : WithBot ℝ) = b := le_antisymm (clip_le _) (h3.symm.le.trans c2)
        rw [h3, h4, h2]
    · have ht : t < (last : WithBot ℝ) := not_le.1 h1
      have h2 : clip first last t < last := (min_le_right _ _).trans_lt (lower_lt_of_after ht hfl)
      have h3 := up t ht
      have h5 : 0 < K - clip first last t := by linarith
      have h6 : 0 < K - clip a b t := by linarith
      rcases le_total s first with h7 | h7
      · have e : ∀ u : WithBot ℝ, u ≤ (first : WithBot ℝ) → clip first last u = first := by
          intro u hu
          have : lower first u = first := by
            induction u with
            | bot => rfl
            | coe u => exact max_eq_left (WithBot.coe_le_coe.1 hu)
          show min last (lower first u) = first
          rw [this, min_eq_right hfl.le]
        have h8 := e _ (WithBot.coe_le_coe.2 h7)
        have h9 := e _ (hts.trans (WithBot.coe_le_coe.2 h7))
        rw [h8, h9, div_self (by rw [← h9]; exact h5.ne')]
        exact (div_le_one h6).2 (by linarith)
      · have h8 : clip first last (s : WithBot ℝ) ≤ clip a b (s : WithBot ℝ) := by
          show min last (max first s) ≤ min b (max a s)
          rw [max_eq_right h7, max_eq_right (ha.trans h7)]
          exact min_le_min_right _ hb
        exact div_le_div₀ (by linarith) (by linarith) h5 (by linarith)

lemma prod_le {f g : Row → ℝ} {l : List Row} (h0 : ∀ row ∈ l, 0 ≤ f row) (h : ∀ row ∈ l, f row ≤ g row) : (l.map f).prod ≤ (l.map g).prod := by
  induction l with
  | nil => simp
  | cons q l ih =>
    simp only [List.map_cons, List.prod_cons]
    have h1 := h0 q (by simp)
    have h2 := h q (by simp)
    refine mul_le_mul h2 (ih (fun r hr => h0 r (by simp [hr])) fun r hr => h r (by simp [hr])) ?_ (h1.trans h2)
    exact List.prod_nonneg (by simpa using fun r hr => h0 r (by simp [hr]))

lemma known_or (h : Mixed rows first last) {row : Row} (hrow : row ∈ rows) : (∃ x, row.seen = .failedAt x) ∨ ∃ s, Running row s :=
  (h.kinds row hrow).imp (fun ⟨x, hx, _⟩ => ⟨x, hx⟩) id

lemma lik_nonneg (h : Mixed rows first last) (hab : a < b) (hp : 0 < p) (hp1 : p ≤ 1) : 0 ≤ lik rows a b p :=
  List.prod_nonneg (by simpa using fun row hrow => rpow_nonneg (share_nonneg hab hp hp1 (h.legal row hrow) (known_or h hrow)) _)

/-- A law that leaves a failure out has the likelihood 0. -/
lemma lik_outside (h : Mixed rows first last) (hn : ¬(a ≤ first ∧ last ≤ b)) : lik rows a b p = 0 := by
  have key : ∀ y, (∃ row ∈ rows, row.seen = .failedAt y) → ¬(a ≤ y ∧ y ≤ b) → lik rows a b p = 0 := by
    rintro y ⟨⟨seen, t, r, w⟩, hrow, hs⟩ hy
    obtain rfl : seen = .failedAt y := hs
    exact List.prod_eq_zero (List.mem_map.2 ⟨_, hrow, by rw [share_failed_outside hy, zero_rpow (h.legal _ hrow).1.ne']⟩)
  by_cases h1 : a ≤ first ∧ first ≤ b
  · refine key last h.at_last fun h2 => hn ⟨h1.1, h2.2⟩
  · exact key first h.at_first h1

/-- **Theorem 2** of uniform_any.rst, the ends. With a limited share, for every law and share there is a share with which the Uniform from the first failure to the last is as good or better, whenever the units entered. -/
theorem share_ends (h : Mixed rows first last) (he : UniformAnyFailures.NoneEndsAt rows first) (hfl : first < last) (hab : a < b) (hp : 0 < p) (hp1 : p ≤ 1) :
    ∃ p', 0 < p' ∧ p' ≤ 1 ∧ lik rows a b p ≤ lik rows first last p' := by
  by_cases hn : a ≤ first ∧ last ≤ b
  · obtain ⟨n0, n1, -⟩ := newShare_spec (p := p) hfl hab hp hp1 hn.2
    refine ⟨_, n0, n1, prod_le (fun row hrow => rpow_nonneg (share_nonneg hab hp hp1 (h.legal row hrow) (known_or h hrow)) _) fun row hrow => ?_⟩
    exact rpow_le_rpow (share_nonneg hab hp hp1 (h.legal row hrow) (known_or h hrow)) (share_le h he hfl hab hp hp1 hn.1 hn.2 hrow) (h.legal row hrow).1.le
  · exact ⟨1, one_pos, le_rfl, by rw [lik_outside h hn]; exact lik_nonneg h hfl one_pos le_rfl⟩

/-! ## One best share -/

/-- No unit entered after `first` and no window ends. -/
def FromTheStart (rows : List Row) (first : ℝ) : Prop := ∀ row ∈ rows, row.t ≤ (first : WithBot ℝ) ∧ row.r = ⊤

/-- What a row adds is `p` times a number for a failure, and `1 - p c` for a unit still running, `0 ≤ c ≤ 1`. -/
lemma share_line (h : Mixed rows first last) (hs : FromTheStart rows first) (hfl : first < last) {row : Row} (hrow : row ∈ rows) :
    (∃ x, row.seen = .failedAt x) ∧ (∀ p, share first last p row = p * (1 / (last - first))) ∨
      ∃ c, 0 ≤ c ∧ c ≤ 1 ∧ ∀ p, share first last p row = 1 - p * c := by
  have hk := h.kinds row hrow
  have hf := hs row hrow
  have e : clip first last row.t = first := by
    have : lower first row.t = first := by
      have := hf.1
      generalize row.t = t at this
      induction t with
      | bot => rfl
      | coe u => exact max_eq_left (WithBot.coe_le_coe.1 this)
    show min last (lower first row.t) = first
    rw [this, min_eq_right hfl.le]
  obtain ⟨seen, t, r, w⟩ := row
  obtain rfl : r = ⊤ := hf.2
  have e1 : ∀ p, chance first last p t ⊤ = 1 := by
    intro p
    show 1 - failed first last p t = 1
    rw [failed, show clip first last t = first from e]; simp
  rcases hk with ⟨x, hx, hx1, hx2⟩ | ⟨s, hs, -⟩
  · obtain rfl : seen = .failedAt x := hx
    refine Or.inl ⟨⟨x, rfl⟩, fun p => ?_⟩
    show p * dens first last x / chance first last p t ⊤ = _
    rw [e1, dens, ite_eq_left ⟨hx1, hx2⟩, div_one]
  · obtain rfl : seen = .within (s : WithBot ℝ) ⊤ := hs
    have hd : 0 < last - first := sub_pos.2 hfl
    refine Or.inr ⟨(clip first last (s : WithBot ℝ) - first) / (last - first), div_nonneg (sub_nonneg.2 (clip_ge hfl.le _)) hd.le,
      (div_le_one hd).2 (sub_le_sub_right (clip_le _) _), fun p => ?_⟩
    show chance first last p (s : WithBot ℝ) ⊤ / chance first last p t ⊤ = _
    rw [e1, div_one]; rfl

lemma log_lik_eq {rows : List Row} (h : ∀ row ∈ rows, 0 < share a b p row) : 0 < lik rows a b p ∧ log (lik rows a b p) = (rows.map fun row => row.w * log (share a b p row)).sum := by
  induction rows with
  | nil => simp [lik]
  | cons row rest ih =>
    obtain ⟨h1, h2⟩ := ih fun q hq => h q (by simp [hq])
    have hr := h row (by simp)
    have e1 : lik (row :: rest) a b p = share a b p row ^ row.w * lik rest a b p := by simp [lik]
    rw [e1]
    refine ⟨mul_pos (rpow_pos_of_pos hr _) h1, ?_⟩
    rw [log_mul (rpow_pos_of_pos hr _).ne' h1.ne', log_rpow hr, h2]; simp

/-- **Theorem 2** of uniform_any.rst, one best share. If no unit entered after the first failure and no window ends, there is exactly one share `p` for which the Uniform from the first failure to the last is a best answer among all laws and shares. -/
theorem share_one_best (h : Mixed rows first last) (hs : FromTheStart rows first) (hfl : first < last) :
    ∃! p, (0 < p ∧ p ≤ 1) ∧ ∀ a' b' p', a' < b' → 0 < p' → p' ≤ 1 → lik rows a' b' p' ≤ lik rows first last p := by
  have he : UniformAnyFailures.NoneEndsAt rows first := fun row hrow _ => by rw [(hs row hrow).2]; exact WithTop.coe_lt_top _
  have hd : 0 < last - first := sub_pos.2 hfl
  -- the likelihood is continuous in `p`, 0 at 0 and above 0 at 1 / 2
  have cont : Continuous fun p => lik rows first last p := by
    refine continuous_list_prod _ fun row hrow => ?_
    have hw := (h.legal row hrow).1
    refine Continuous.rpow_const ?_ fun _ => Or.inr hw.le
    rcases share_line h hs hfl hrow with ⟨-, h1⟩ | ⟨c, -, -, h1⟩ <;> simp only [h1] <;> fun_prop
  have half : 0 < lik rows first last (1 / 2) := by
    refine (log_lik_eq fun row hrow => ?_).1
    rcases share_line h hs hfl hrow with ⟨-, h1⟩ | ⟨c, h0, h2, h1⟩ <;> rw [h1]
    · positivity
    · linarith
  have zero : lik rows first last 0 = 0 := by
    obtain ⟨row, hrow, hx⟩ := h.at_first
    refine List.prod_eq_zero (List.mem_map.2 ⟨row, hrow, ?_⟩)
    rcases share_line h hs hfl hrow with ⟨-, h1⟩ | ⟨c, h0, h2, h1⟩
    · show share first last 0 row ^ row.w = 0
      rw [h1, zero_mul, zero_rpow (h.legal row hrow).1.ne']
    · exfalso
      have := h1 0
      obtain ⟨seen, t, r, w⟩ := row
      obtain rfl : seen = .failedAt first := hx
      have h3 : share first last 0 ⟨.failedAt first, t, r, w⟩ = 0 := by
        show 0 * dens first last first / _ = 0
        simp
      rw [h3] at this; norm_num at this
  obtain ⟨p, ⟨hp0, hp1⟩, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.2 zero_le_one) (cont.continuousOn (s := Icc (0:ℝ) 1))
  have hbig : ∀ q, 0 ≤ q → q ≤ 1 → lik rows first last q ≤ lik rows first last p := fun q h0 h1 => hmax ⟨h0, h1⟩
  have hppos : 0 < p := by
    refine hp0.lt_of_ne fun h0 => ?_
    have := hbig (1 / 2) (by norm_num) (by norm_num)
    rw [← h0, zero] at this
    linarith
  refine ⟨p, ⟨⟨hppos, hp1⟩, fun a' b' p' hab h0 h1 => ?_⟩, ?_⟩
  · obtain ⟨q, q0, q1, hq⟩ := share_ends h he hfl hab h0 h1
    exact hq.trans (hbig q q0.le q1)
  · rintro q ⟨⟨hq0, hq1⟩, hq⟩
    by_contra hne
    -- at the middle of two best shares the likelihood would be higher
    have same : lik rows first last q = lik rows first last p := le_antisymm (hbig q hq0.le hq1) (hq _ _ _ hfl hppos hp1)
    have top : 0 < lik rows first last p := half.trans_le (hbig _ (by norm_num) (by norm_num))
    -- every row is possible where the likelihood is above 0
    have every : ∀ q, 0 < q → q ≤ 1 → 0 < lik rows first last q → ∀ row ∈ rows, 0 < share first last q row := by
      intro q h0 h1 hq row hrow
      refine (share_nonneg hfl h0 h1 (h.legal row hrow) (known_or h hrow)).lt_of_ne fun h2 => ?_
      refine hq.ne' (List.prod_eq_zero (List.mem_map.2 ⟨row, hrow, ?_⟩))
      rw [← h2, zero_rpow (h.legal row hrow).1.ne']
    have ep := every p hppos hp1 top
    have eq' := every q hq0 hq1 (same ▸ top)
    set m := (p + q) / 2 with hm
    have em : ∀ row ∈ rows, share first last m row = (share first last p row + share first last q row) / 2 := by
      intro row hrow
      rcases share_line h hs hfl hrow with ⟨-, h1⟩ | ⟨c, -, -, h1⟩ <;> rw [h1, h1, h1, hm] <;> ring
    have pm : ∀ row ∈ rows, 0 < share first last m row := fun row hrow => by
      rw [em row hrow]; linarith [ep row hrow, eq' row hrow]
    have l1 := log_lik_eq ep
    have l2 := log_lik_eq eq'
    have l3 := log_lik_eq pm
    have mid : ∀ x y : ℝ, 0 < x → 0 < y → (log x + log y) / 2 ≤ log ((x + y) / 2) := by
      intro x y hx hy
      have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) (show (0:ℝ) ≤ 1 / 2 by norm_num) (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
      simp only [smul_eq_mul] at this
      have e : (x + y) / 2 = 1 / 2 * x + 1 / 2 * y := by ring
      rw [e]; linarith
    have mid' : ∀ x y : ℝ, 0 < x → 0 < y → x ≠ y → (log x + log y) / 2 < log ((x + y) / 2) := by
      intro x y hx hy hxy
      have := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) hxy (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 1 / 2 by norm_num) (by norm_num)
      simp only [smul_eq_mul] at this
      have e : (x + y) / 2 = 1 / 2 * x + 1 / 2 * y := by ring
      rw [e]; linarith
    have hlt : (rows.map fun row => row.w * ((log (share first last p row) + log (share first last q row)) / 2)).sum
        < (rows.map fun row => row.w * log (share first last m row)).sum := by
      refine List.sum_lt_sum _ _ (fun row hrow => ?_) ?_
      · rw [em row hrow]
        exact mul_le_mul_of_nonneg_left (mid _ _ (ep row hrow) (eq' row hrow)) (h.legal row hrow).1.le
      · obtain ⟨row, hrow, hx⟩ := h.at_first
        refine ⟨row, hrow, ?_⟩
        rw [em row hrow]
        refine mul_lt_mul_of_pos_left (mid' _ _ (ep row hrow) (eq' row hrow) ?_) (h.legal row hrow).1
        have hv : ∀ q, share first last q row = q * (1 / (last - first)) := by
          rcases share_line h hs hfl hrow with ⟨-, h1⟩ | ⟨c, -, -, h1⟩
          · exact h1
          · exfalso
            have := h1 0
            obtain ⟨seen, t, r, w⟩ := row
            obtain rfl : seen = .failedAt first := hx
            have h3 : share first last 0 ⟨.failedAt first, t, r, w⟩ = 0 := by
              show 0 * dens first last first / _ = 0
              simp
            rw [h3] at this; norm_num at this
        rw [hv, hv]
        intro h4
        exact hne (mul_right_cancel₀ (one_div_pos.2 hd).ne' h4).symm
    have split : (rows.map fun row => row.w * ((log (share first last p row) + log (share first last q row)) / 2)).sum
        = ((rows.map fun row => row.w * log (share first last p row)).sum + (rows.map fun row => row.w * log (share first last q row)).sum) / 2 := by
      clear * -
      induction rows with
      | nil => simp
      | cons r l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
    rw [split, ← l1.2, ← l2.2, ← l3.2, same] at hlt
    have h5 := hbig m (by linarith) (by linarith)
    have h6 := log_le_log l3.1 h5
    linarith

end Surpyval.UniformAnyShare

#print axioms Surpyval.UniformAnyShare.share_ends
#print axioms Surpyval.UniformAnyShare.share_one_best
