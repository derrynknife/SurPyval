import SurpyvalProofs.UniformAnyRunning

/-!
# The Uniform for any data: when there is a best answer

**Theorem 5** of `docs/proofs/uniform_any.rst`. Rows of every kind, in windows of every kind, with `α < β`, and no unit that failed at a known age `α` that is the end of its own window.

* `Side rows α β a b` says that the laws `[a n, b n]` run to a place where nothing is reached: `b → ∞` or `a → -∞` or both; or `a → α`, where some range and its window both end at `α`; or `b → β`, where some range and its window both begin at `β`.
* `IsLimit rows α β L`: the likelihood tends to `L` along such laws. (`L` is a number from 0 on, or `⊤`. Its log is the page's limit; 0 is the page's minus infinity.)
* `best_iff_above_limits`: there is a best answer exactly if some law is at least as likely as every such limit.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyLimits

open UniformAnyDefinitions UniformAnyLines UniformAnyNoWindows UniformAnyOneAge

/-- Any data with `α < β`. -/
structure Data (rows : List Row) (α β : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  low : alpha rows = α
  high : beta rows = β
  lt : α < β
  clear : ∀ row ∈ rows, row.seen = .failedAt α → row.r ≠ (α : WithTop ℝ)

/-- Some range and its window both end at `α`. -/
def EndsWithWindow (rows : List Row) (α : ℝ) : Prop := ∃ row ∈ rows, (∃ s, row.seen = .within s (α : WithTop ℝ)) ∧ row.r = (α : WithTop ℝ)

/-- Some range and its window both begin at `β`. -/
def BeginsWithWindow (rows : List Row) (β : ℝ) : Prop := ∃ row ∈ rows, (∃ e, row.seen = .within (β : WithBot ℝ) e) ∧ row.t = (β : WithBot ℝ)

/-- The laws run to a place where nothing is reached. -/
def Side (rows : List Row) (α β : ℝ) (a b : ℕ → ℝ) : Prop :=
  (Tendsto b atTop atTop ∨ Tendsto a atTop atBot) ∨ (EndsWithWindow rows α ∧ Tendsto a atTop (𝓝 α)) ∨ (BeginsWithWindow rows β ∧ Tendsto b atTop (𝓝 β))

/-- `L` is a limit of the likelihood along such laws. -/
def IsLimit (rows : List Row) (α β : ℝ) (L : EReal) : Prop :=
  ∃ a b : ℕ → ℝ, (∀ n, a n < b n) ∧ Side rows α β a b ∧ Tendsto (fun n => (lik rows (a n) (b n) : EReal)) atTop (𝓝 L)

variable {rows : List Row} {α β : ℝ}

lemma known_ge (h : Data rows α β) {x w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ} (hrow : (⟨.failedAt x, t, r, w⟩ : Row) ∈ rows) : α ≤ x ∧ x ≤ β := by
  have h1 := le_alpha.1 h.low.ge _ hrow
  have h2 := beta_le.1 h.high.le _ hrow
  exact ⟨EReal.coe_le_coe_iff.1 h1, EReal.coe_le_coe_iff.1 h2⟩

lemma end_ge (h : Data rows α β) {s : WithBot ℝ} {e : WithTop ℝ} {w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ}
    (hrow : (⟨.within s e, t, r, w⟩ : Row) ∈ rows) : (α : WithTop ℝ) ≤ e := by
  have := le_alpha.1 h.low.ge _ hrow
  induction e with
  | top => exact le_top
  | coe e => exact WithTop.coe_le_coe.2 (EReal.coe_le_coe_iff.1 this)

lemma start_le (h : Data rows α β) {s : WithBot ℝ} {e : WithTop ℝ} {w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ}
    (hrow : (⟨.within s e, t, r, w⟩ : Row) ∈ rows) : s ≤ (β : WithBot ℝ) := by
  have := beta_le.1 h.high.le _ hrow
  induction s with
  | bot => exact bot_le
  | coe s => exact WithBot.coe_le_coe.2 (EReal.coe_le_coe_iff.1 this)

lemma lower_lt_of_lt {a x : ℝ} {s : WithBot ℝ} (ha : a < x) (hs : s < (x : WithBot ℝ)) : lower a s < x := lower_lt_of_after hs ha

lemma lt_upper_of_lt {b x : ℝ} {e : WithTop ℝ} (hb : x < b) (he : (x : WithTop ℝ) < e) : x < upper b e := by
  induction e with
  | top => exact hb
  | coe e => exact lt_min hb (WithTop.coe_lt_coe.1 he)

lemma proper_iff {s : WithBot ℝ} {e : WithTop ℝ} (h : Proper s e) {x : ℝ} (hx : e = (x : WithTop ℝ)) : s < (x : WithBot ℝ) := by
  obtain ⟨y, h1, h2⟩ := h
  subst hx
  exact h1.trans_le (WithBot.coe_le_coe.2 (WithTop.coe_le_coe.1 h2))

lemma proper_iff' {s : WithBot ℝ} {e : WithTop ℝ} (h : Proper s e) {x : ℝ} (hx : s = (x : WithBot ℝ)) : (x : WithTop ℝ) < e := by
  obtain ⟨y, h1, h2⟩ := h
  subst hx
  exact (WithTop.coe_lt_coe.2 (WithBot.coe_lt_coe.1 h1)).trans_le h2

/-- Away from the last two kinds of place every window has a length above 0. -/
lemma window_pos_at (h : Data rows α β) {a b : ℝ} (ha : a ≤ α) (hb : β ≤ b) (h2 : ¬(a = α ∧ EndsWithWindow rows α)) (h3 : ¬(b = β ∧ BeginsWithWindow rows β))
    {row : Row} (hrow : row ∈ rows) : 0 < len a b row.t row.r := by
  have hab : a < b := by linarith [h.lt]
  have hl := h.legal row hrow
  have hcl := h.clear row hrow
  have k2 : a = α → ∀ s, row.seen = .within s (α : WithTop ℝ) → row.r ≠ (α : WithTop ℝ) := fun h4 s h5 h6 => h2 ⟨h4, row, hrow, ⟨s, h5⟩, h6⟩
  have k3 : b = β → ∀ e, row.seen = .within (β : WithBot ℝ) e → row.t ≠ (β : WithBot ℝ) := fun h4 s h5 h6 => h3 ⟨h4, row, hrow, ⟨s, h5⟩, h6⟩
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x =>
    obtain ⟨x1, x2⟩ := known_ge h hrow
    refine len_pos_of_known hab hl.2.1 hl.2.2 (ha.trans x1) (x2.trans hb) ?_
    rcases (ha.trans x1).lt_or_eq with h4 | h4
    · exact Or.inl h4
    · obtain rfl : x = α := le_antisymm (h4 ▸ ha) x1
      exact Or.inr (lt_of_le_of_ne hl.2.2 (Ne.symm (hcl rfl)))
  | within s e =>
    obtain ⟨-, hts, her, hpr, -⟩ := hl
    have e1 := end_ge h hrow
    have s1 := start_le h hrow
    rw [len_pos_iff]
    show lower a t < upper b r
    -- the window begins before `β`, or before `b`
    have ht : t < (b : WithBot ℝ) := by
      rcases hb.lt_or_eq with h4 | h4
      · exact (hts.trans s1).trans_lt (WithBot.coe_lt_coe.2 h4)
      · rcases (hts.trans s1).lt_or_eq with h5 | h5
        · rwa [← h4]
        · exfalso
          have : s = (β : WithBot ℝ) := le_antisymm s1 (h5 ▸ hts)
          exact k3 h4.symm e (by rw [this]) h5
    have hr : (a : WithTop ℝ) < r := by
      rcases ha.lt_or_eq with h4 | h4
      · exact ((WithTop.coe_lt_coe.2 h4).trans_le e1).trans_le her
      · rcases (e1.trans her).lt_or_eq with h5 | h5
        · rwa [h4]
        · exfalso
          have : e = (α : WithTop ℝ) := le_antisymm (h5 ▸ her) e1
          exact k2 h4 s (by rw [this]) h5.symm
    obtain ⟨y, y1, y2⟩ := hpr
    -- the ends one by one
    have low1 : lower a t < b := lower_lt_of_lt hab ht
    induction r with
    | top => exact low1
    | coe r =>
      refine lt_min low1 (lower_lt_of_lt (WithTop.coe_lt_coe.1 hr) ?_)
      exact (hts.trans_lt y1).trans_le (WithBot.coe_le_coe.2 (WithTop.coe_le_coe.1 (y2.trans her)))

lemma len_continuous₂ (s : WithBot ℝ) (e : WithTop ℝ) : Continuous fun p : ℝ × ℝ => len p.1 p.2 s e := by
  have h1 : Continuous fun p : ℝ × ℝ => upper p.2 e := by
    induction e with
    | top => exact continuous_snd
    | coe e => exact continuous_snd.min continuous_const
  have h2 : Continuous fun p : ℝ × ℝ => lower p.1 s := by
    induction s with
    | bot => exact continuous_fst
    | coe s => exact continuous_fst.max continuous_const
  exact continuous_const.max (h1.sub h2)

/-- There the likelihood is continuous among the laws with `a ≤ α` and `β ≤ b`. -/
lemma lik_tendsto (h : Data rows α β) {a b : ℝ} (ha : a ≤ α) (hb : β ≤ b) (h2 : ¬(a = α ∧ EndsWithWindow rows α)) (h3 : ¬(b = β ∧ BeginsWithWindow rows β)) :
    Tendsto (fun p : ℝ × ℝ => lik rows p.1 p.2) (𝓝[{p | p.1 ≤ α ∧ β ≤ p.2}] (a, b)) (𝓝 (lik rows a b)) := by
  have hab : a < b := by linarith [h.lt]
  have each : ∀ row ∈ rows, Tendsto (fun p : ℝ × ℝ => row.share p.1 p.2 ^ row.w) (𝓝[{p | p.1 ≤ α ∧ β ≤ p.2}] (a, b)) (𝓝 (row.share a b ^ row.w)) := by
    intro row hrow
    have hwin := window_pos_at h ha hb h2 h3 hrow
    refine Tendsto.rpow_const ?_ (Or.inr (h.legal row hrow).1.le)
    have cw := ((len_continuous₂ row.t row.r).tendsto (a, b)).mono_left (nhdsWithin_le_nhds (s := {p | p.1 ≤ α ∧ β ≤ p.2}))
    have hself : ∀ᶠ p in 𝓝[{p : ℝ × ℝ | p.1 ≤ α ∧ β ≤ p.2}] (a, b), p.1 ≤ α ∧ β ≤ p.2 := self_mem_nhdsWithin
    obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x =>
      obtain ⟨x1, x2⟩ := known_ge h hrow
      rw [share_failedAt hab ⟨ha.trans x1, x2.trans hb⟩]
      refine Tendsto.congr' ?_ (tendsto_const_nhds.div cw hwin.ne')
      filter_upwards [hself] with p hp
      exact (share_failedAt (by linarith [hp.1, hp.2, h.lt]) ⟨hp.1.trans x1, x2.trans hp.2⟩).symm
    | within s e =>
      rw [share_within hab]
      have cs := ((len_continuous₂ s e).tendsto (a, b)).mono_left (nhdsWithin_le_nhds (s := {p | p.1 ≤ α ∧ β ≤ p.2}))
      refine Tendsto.congr' ?_ (cs.div cw hwin.ne')
      filter_upwards [hself] with p hp
      exact (share_within (by linarith [hp.1, hp.2, h.lt])).symm
  have gen : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) →
      Tendsto (fun p : ℝ × ℝ => (l.map fun row => row.share p.1 p.2 ^ row.w).prod) (𝓝[{p | p.1 ≤ α ∧ β ≤ p.2}] (a, b)) (𝓝 (l.map fun row => row.share a b ^ row.w).prod) := by
    intro l
    induction l with
    | nil => intro _; simpa using tendsto_const_nhds
    | cons r l ih =>
      intro hsub
      simp only [List.map_cons, List.prod_cons]
      exact (each r (hsub r (by simp))).mul (ih fun q hq => hsub q (by simp [hq]))
  exact gen rows fun _ h => h

/-- A law outside `a ≤ α`, `β ≤ b` has the likelihood 0. -/
lemma lik_out (h : Data rows α β) {a b : ℝ} (hn : ¬(a ≤ α ∧ β ≤ b)) : lik rows a b = 0 := by
  refine lik_eq_zero h.legal fun hp => hn ?_
  obtain ⟨h1, h2⟩ := ends_of_possible hp
  rw [h.low] at h1
  rw [h.high] at h2
  exact ⟨EReal.coe_le_coe_iff.1 h1, EReal.coe_le_coe_iff.1 h2⟩

/-- A sequence of numbers that is not bounded above has a part that goes to infinity. -/
lemma part_to_top {b : ℕ → ℝ} (h : ¬BddAbove (range b)) : ∃ φ : ℕ → ℕ, StrictMono φ ∧ Tendsto (b ∘ φ) atTop atTop := by
  have key : ∀ M : ℕ, ∃ᶠ n in atTop, (M : ℝ) < b n := by
    intro M
    rw [frequently_atTop]
    intro N
    by_contra hn
    push Not at hn
    refine h ⟨max M (∑ k ∈ Finset.range N, |b k|), ?_⟩
    rintro _ ⟨n, rfl⟩
    rcases lt_or_ge n N with h1 | h1
    · exact ((le_abs_self _).trans (Finset.single_le_sum (f := fun k => |b k|) (fun k _ => abs_nonneg _) (Finset.mem_range.2 h1))).trans (le_max_right _ _)
    · exact (hn n h1).trans (le_max_left _ _)
  obtain ⟨φ, hφ, h2⟩ := extraction_forall_of_frequently key
  exact ⟨φ, hφ, tendsto_atTop_mono (fun n => (h2 n).le) tendsto_natCast_atTop_atTop⟩

/-- **Theorem 5** of uniform_any.rst. For any data with `α < β`, and no unit that failed at a known age `α` that is the end of its own window, there is a best answer exactly if some law is at least as likely as every limit of the likelihood along laws with `b → ∞`,
`a → -∞`, `a → α` where a range and its window end there, or `b → β` where a range and its window begin there. -/
theorem best_iff_above_limits (h : Data rows α β) :
    (∃ a b, IsBest rows a b) ↔ ∃ a b, a < b ∧ ∀ L, IsLimit rows α β L → L ≤ (lik rows a b : EReal) := by
  constructor
  · rintro ⟨a, b, hB⟩
    refine ⟨a, b, hB.1, ?_⟩
    rintro L ⟨a', b', hab, -, hL⟩
    exact le_of_tendsto' hL fun n => EReal.coe_le_coe_iff.2 (hB.2 _ _ (hab n))
  · rintro ⟨a, b, hab, hlim⟩
    by_contra hnone
    -- the least upper bound of the likelihood, and laws that go to it
    set S : Set EReal := {y | ∃ p : ℝ × ℝ, p.1 < p.2 ∧ y = (lik rows p.1 p.2 : EReal)} with hS
    have hne : S.Nonempty := ⟨_, (a, b), hab, rfl⟩
    obtain ⟨y, -, hy, hyS⟩ := exists_seq_tendsto_sSup hne (OrderTop.bddAbove S)
    choose p hp hpy using hyS
    set M := sSup S with hM
    have hM' : ∀ a' b', a' < b' → (lik rows a' b' : EReal) ≤ M := fun a' b' h' => le_sSup ⟨(a', b'), h', rfl⟩
    have hbig : (lik rows a b : EReal) < M := by
      refine lt_of_le_of_ne (hM' a b hab) fun he => hnone ⟨a, b, hab, fun a' b' h' => ?_⟩
      exact EReal.coe_le_coe_iff.1 (he ▸ hM' a' b' h')
    have htends : Tendsto (fun n => (lik rows (p n).1 (p n).2 : EReal)) atTop (𝓝 M) := hy.congr hpy
    have hM0 : (0 : EReal) < M := lt_of_le_of_lt (EReal.coe_nonneg.2 (lik_nonneg hab)) hbig
    -- no part of them runs to such a place
    have noside : ∀ φ : ℕ → ℕ, StrictMono φ → ¬Side rows α β (fun n => (p (φ n)).1) (fun n => (p (φ n)).2) := by
      intro φ hφ hs
      exact absurd (hlim M ⟨_, _, fun n => hp (φ n), hs, htends.comp hφ.tendsto_atTop⟩) (not_le.2 hbig)
    have bddb : BddAbove (range fun n => (p n).2) := by
      by_contra hn
      obtain ⟨φ, hφ, h1⟩ := part_to_top hn
      exact noside φ hφ (Or.inl (Or.inl h1))
    have bdda : BddAbove (range fun n => -(p n).1) := by
      by_contra hn
      obtain ⟨φ, hφ, h1⟩ := part_to_top hn
      refine noside φ hφ (Or.inl (Or.inr ?_))
      refine (tendsto_neg_atTop_atBot.comp h1).congr fun n => ?_
      exact neg_neg _
    -- from some point on they hold `α` and `β`
    have hin : ∀ᶠ n in atTop, (p n).1 ≤ α ∧ β ≤ (p n).2 := by
      filter_upwards [htends.eventually (lt_mem_nhds hM0)] with n hn
      by_contra h1
      rw [lik_out h h1] at hn
      exact lt_irrefl _ hn
    obtain ⟨B, hB⟩ := bddb
    obtain ⟨A, hA⟩ := bdda
    obtain ⟨N, hN⟩ := eventually_atTop.1 hin
    have hcomp : IsCompact (Icc (-A) α ×ˢ Icc β B) := isCompact_Icc.prod isCompact_Icc
    have hmem : ∀ n, p (n + N) ∈ Icc (-A) α ×ˢ Icc β B := by
      intro n
      obtain ⟨h1, h2⟩ := hN (n + N) (by omega)
      have h3 : -(p (n + N)).1 ≤ A := hA ⟨n + N, rfl⟩
      have h4 : (p (n + N)).2 ≤ B := hB ⟨n + N, rfl⟩
      exact ⟨⟨by linarith, h1⟩, ⟨h2, h4⟩⟩
    obtain ⟨q, hq, φ, hφ, hlimq⟩ := hcomp.tendsto_subseq hmem
    have hφ' : StrictMono fun n => φ n + N := fun m n hmn => by have := hφ hmn; show φ m + N < φ n + N; omega
    have q1 : q.1 ≤ α := hq.1.2
    have q2 : β ≤ q.2 := hq.2.1
    have hqab : q.1 < q.2 := by linarith [h.lt]
    have t1 : Tendsto (fun n => (p (φ n + N)).1) atTop (𝓝 q.1) := (continuous_fst.tendsto q).comp hlimq
    have t2 : Tendsto (fun n => (p (φ n + N)).2) atTop (𝓝 q.2) := (continuous_snd.tendsto q).comp hlimq
    have n2 : ¬(q.1 = α ∧ EndsWithWindow rows α) := by
      rintro ⟨h1, h2⟩
      exact noside _ hφ' (Or.inr (Or.inl ⟨h2, h1 ▸ t1⟩))
    have n3 : ¬(q.2 = β ∧ BeginsWithWindow rows β) := by
      rintro ⟨h1, h2⟩
      exact noside _ hφ' (Or.inr (Or.inr ⟨h2, h1 ▸ t2⟩))
    have hc := lik_tendsto h q1 q2 n2 n3
    have hw : Tendsto (fun n => p (φ n + N)) atTop (𝓝[{p | p.1 ≤ α ∧ β ≤ p.2}] (q.1, q.2)) :=
      tendsto_nhdsWithin_iff.2 ⟨hlimq, Eventually.of_forall fun n => ⟨(hmem (φ n)).1.2, (hmem (φ n)).2.1⟩⟩
    have e1 : Tendsto (fun n => (lik rows (p (φ n + N)).1 (p (φ n + N)).2 : EReal)) atTop (𝓝 (lik rows q.1 q.2 : EReal)) :=
      (continuous_coe_real_ereal.tendsto _).comp (hc.comp hw)
    have e2 : M = (lik rows q.1 q.2 : EReal) := tendsto_nhds_unique (htends.comp hφ'.tendsto_atTop) e1
    exact hnone ⟨q.1, q.2, hqab, fun a' b' h' => EReal.coe_le_coe_iff.1 (e2 ▸ hM' a' b' h')⟩

end Surpyval.UniformAnyLimits

#print axioms Surpyval.UniformAnyLimits.best_iff_above_limits
