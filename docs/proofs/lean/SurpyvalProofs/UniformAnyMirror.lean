import SurpyvalProofs.UniformAnyNone

/-!
# The Uniform for any data: the mirror images of Theorem 10

The mirror images of **Theorem 10 (a) and (b)** of `docs/proofs/uniform_any.rst`, for `a → -∞` and for `b → β`. With `mirror` every age `x` becomes `-x`, and the law on `[a, b]` that on `[-b, -a]` (`lik_mirror`).
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyMirror

open UniformAnyDefinitions UniformAnyLines UniformAnyLimits UniformAnyRays UniformAnyNone UniformAnyOneAge

variable {rows : List Row} {a b : ℝ}

/-! ## The likelihood in the mirror -/

lemma upper_flip (a : ℝ) (s : WithBot ℝ) : upper (-a) (flipStart s) = -lower a s := by
  induction s with
  | bot => rfl
  | coe s => exact min_neg_neg a s

lemma lower_flip (b : ℝ) (e : WithTop ℝ) : lower (-b) (flipEnd e) = -upper b e := by
  induction e with
  | top => rfl
  | coe e => exact max_neg_neg b e

lemma len_flip (a b : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : len (-b) (-a) (flipEnd e) (flipStart s) = len a b s e := by
  rw [len, len, upper_flip, lower_flip]; congr 1; ring

lemma share_mirror (a b : ℝ) (row : Row) : (mirror row).share (-b) (-a) = row.share a b := by
  have hd : -a - -b = b - a := by ring
  have e1 : UniformAnyDefinitions.chance (-b) (-a) (mirror row).t (mirror row).r = UniformAnyDefinitions.chance a b row.t row.r := by
    show len (-b) (-a) (flipEnd row.r) (flipStart row.t) / (-a - -b) = _
    rw [len_flip, hd]; rfl
  rw [Row.share, Row.share, e1]
  congr 1
  unfold Row.seenChance mirror
  cases row.seen with
  | failedAt x =>
    show dens (-b) (-a) (-x) = dens a b x
    have : (-b ≤ -x ∧ -x ≤ -a) ↔ (a ≤ x ∧ x ≤ b) := by rw [neg_le_neg_iff, neg_le_neg_iff, and_comm]
    unfold dens
    rw [hd]
    simp only [this]
  | within s e =>
    show len (-b) (-a) (flipEnd e) (flipStart s) / (-a - -b) = _
    rw [len_flip, hd]; rfl

lemma lik_mirror (rows : List Row) (a b : ℝ) : lik (rows.map mirror) (-b) (-a) = lik rows a b := by
  unfold lik
  rw [List.map_map]
  congr 1
  exact List.map_congr_left fun row _ => by simp only [Function.comp, share_mirror]; rfl

lemma fair_mirror {row : Row} (h : Fair row) : Fair (mirror row) := ⟨h.1, (sound_mirror ⟨h.1.le, h.2⟩).2⟩

/-! ## (a) in the mirror -/

/-- **Theorem 10 (a)** of uniform_any.rst, the mirror image. Let every unit whose window has no start be found failed, one of them at an age before `β`. Then every law with `a` at or before all starts and known ages is below the limit of the likelihood for `a → -∞` with its own `b`. -/
theorem below_far_limit' {α β A : ℝ} (h : Data rows α β) (hE : ∀ row ∈ rows, StartsFrom A row) (ho : ∀ row ∈ rows, row.t = ⊥ → ∃ e, row.seen = .within ⊥ e)
    (h1 : ∃ row ∈ rows, row.t = ⊥ ∧ ∃ e : ℝ, row.seen = .within ⊥ (e : WithTop ℝ) ∧ e < β) (hab : a < b) (hA : a ≤ A) (hpos : 0 < lik rows a b) :
    ∃ L, Tendsto (fun a' => lik rows a' b) atBot (𝓝 L) ∧ IsLimit rows α β (L : EReal) ∧ lik rows a b < L := by
  have hb : β ≤ b := by
    by_contra hn
    rw [lik_out h fun h2 => hn h2.2] at hpos
    exact lt_irrefl _ hpos
  obtain ⟨row, hrow, ht, e, hs, h2⟩ := h1
  have hr : (e : WithTop ℝ) < row.r := by
    have := (h.legal row hrow).2
    rw [hs] at this
    refine this.2.2.2.resolve_left ?_
    rw [ht]; exact lt_irrefl _
  have far := far_rises (rows := rows.map mirror) (a := -b) (b := -a) (B := -A) ?_ ?_ (by linarith) (by linarith) ?_ ?_ (by rw [lik_mirror]; exact hpos)
  · obtain ⟨L, h3, h4⟩ := far
    rw [lik_mirror] at h4
    have h5 : Tendsto (fun a' => lik rows a' b) atBot (𝓝 L) := by
      refine (h3.comp tendsto_neg_atBot_atTop).congr fun a' => ?_
      exact lik_mirror rows a' b
    have seq : Tendsto (fun n : ℕ => a - (n : ℝ)) atTop atBot := by
      have := tendsto_neg_atTop_atBot.comp (tendsto_atTop_add_const_left atTop (-a) (tendsto_natCast_atTop_atTop (R := ℝ)))
      refine this.congr fun n => ?_
      show -(-a + (n:ℝ)) = _; ring
    refine ⟨L, h5, ⟨fun n => a - n, fun _ => b, fun n => by have : (0:ℝ) ≤ n := n.cast_nonneg; linarith, Or.inl (Or.inr seq), ?_⟩, h4⟩
    exact (continuous_coe_real_ereal.tendsto _).comp (h5.comp seq)
  · intro row' hrow'
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hrow'
    exact fair_mirror (fair_of_legal (h.legal q hq))
  · intro row' hrow'
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hrow'
    exact endsBy_mirror (hE q hq)
  · intro row' hrow' hr'
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hrow'
    have hq' : q.t = ⊥ := by
      have : flipStart q.t = ⊤ := hr'
      generalize q.t = t at this
      induction t with
      | bot => rfl
      | coe t => exact absurd this (WithTop.coe_ne_top)
    obtain ⟨e, he⟩ := ho q hq hq'
    exact ⟨flipEnd e, by unfold mirror; rw [he]; rfl⟩
  · refine ⟨mirror row, List.mem_map_of_mem hrow, by show flipStart row.t = ⊤; rw [ht]; rfl, -e, by unfold mirror; rw [hs]; rfl, by linarith, ?_⟩
    show flipEnd row.r < _
    generalize row.r = r at hr
    induction r with
    | top => exact WithBot.bot_lt_coe _
    | coe r => exact WithBot.coe_lt_coe.2 (neg_lt_neg (WithTop.coe_lt_coe.1 hr))

/-! ## (b) in the mirror -/

/-- A range that begins at `β`, where its window begins too. -/
def Special' (β : ℝ) (row : Row) : Prop := (∃ e, row.seen = .within (β : WithBot ℝ) e) ∧ row.t = (β : WithBot ℝ)

open Classical in
/-- `w / (greatest length)` where the window ends at `b₂` or later. -/
noncomputable def gain' (β b₂ : ℝ) (wmax : Row → ℝ) (row : Row) : ℝ := if ¬Special' β row ∧ (b₂ : WithTop ℝ) ≤ row.r then row.w / wmax row else 0

open Classical in
/-- `w / (least length)` where the range ends after `β`. -/
noncomputable def loss' (β : ℝ) (smin : Row → ℝ) (row : Row) : ℝ := if ¬Special' β row ∧ ∃ s e, row.seen = .within s e ∧ (β : WithTop ℝ) < e then row.w / smin row else 0

lemma flipEnd_eq {e : WithTop ℝ} {x : ℝ} : flipEnd e = ((-x : ℝ) : WithBot ℝ) ↔ e = (x : WithTop ℝ) := by
  induction e with
  | top => simp [flipEnd]
  | coe e =>
    show ((-e : ℝ) : WithBot ℝ) = ((-x : ℝ) : WithBot ℝ) ↔ _
    rw [WithBot.coe_inj, WithTop.coe_inj, neg_inj]

lemma flipStart_eq {s : WithBot ℝ} {x : ℝ} : flipStart s = ((-x : ℝ) : WithTop ℝ) ↔ s = (x : WithBot ℝ) := by
  induction s with
  | bot => exact ⟨fun h => absurd h.symm WithTop.coe_ne_top, fun h => absurd h.symm WithBot.coe_ne_bot⟩
  | coe s =>
    show ((-s : ℝ) : WithTop ℝ) = ((-x : ℝ) : WithTop ℝ) ↔ _
    rw [WithTop.coe_inj, WithBot.coe_inj, neg_inj]

lemma flipEnd_lt {e : WithTop ℝ} {x : ℝ} : flipEnd e < ((-x : ℝ) : WithBot ℝ) ↔ (x : WithTop ℝ) < e := by
  induction e with
  | top => simp [flipEnd, WithBot.bot_lt_coe, WithTop.coe_lt_top]
  | coe e =>
    show ((-e : ℝ) : WithBot ℝ) < ((-x : ℝ) : WithBot ℝ) ↔ _
    rw [WithBot.coe_lt_coe, WithTop.coe_lt_coe, neg_lt_neg_iff]

lemma flipEnd_le_iff {e : WithTop ℝ} {x : ℝ} : flipEnd e ≤ ((-x : ℝ) : WithBot ℝ) ↔ (x : WithTop ℝ) ≤ e := by
  induction e with
  | top => simp [flipEnd]
  | coe e =>
    show ((-e : ℝ) : WithBot ℝ) ≤ ((-x : ℝ) : WithBot ℝ) ↔ _
    rw [WithBot.coe_le_coe, WithTop.coe_le_coe, neg_le_neg_iff]

lemma special_mirror {β : ℝ} {row : Row} : Special (-β) (mirror row) ↔ Special' β row := by
  constructor
  · rintro ⟨⟨s', hs⟩, hr⟩
    obtain ⟨s, e, h1, -, h2⟩ := mirror_seen hs
    exact ⟨⟨e, by rw [h1, flipStart_eq.1 h2.symm]⟩, flipStart_eq.1 hr⟩
  · rintro ⟨⟨e, hs⟩, ht⟩
    exact ⟨⟨flipEnd e, by unfold mirror; rw [hs]; rfl⟩, flipStart_eq.2 ht⟩

lemma gain_mirror {β b₂ : ℝ} {wmax : Row → ℝ} (row : Row) : gain (-β) (-b₂) (fun q => wmax (mirror q)) (mirror row) = gain' β b₂ wmax row := by
  unfold gain gain'
  have h1 : ((mirror row).t ≤ ((-b₂ : ℝ) : WithBot ℝ)) ↔ (b₂ : WithTop ℝ) ≤ row.r := flipEnd_le_iff
  have h2 := (not_congr (special_mirror (β := β) (row := row))).and h1
  split_ifs with h3 h4 h4
  · show row.w / wmax (mirror (mirror row)) = _; rw [mirror_mirror]
  · exact absurd (h2.1 h3) h4
  · exact absurd (h2.2 h4) h3
  · rfl

lemma loss_mirror {β : ℝ} {smin : Row → ℝ} (row : Row) : loss (-β) (fun q => smin (mirror q)) (mirror row) = loss' β smin row := by
  unfold loss loss'
  have h1 : (∃ s e, (mirror row).seen = .within s e ∧ s < ((-β : ℝ) : WithBot ℝ)) ↔ ∃ s e, row.seen = .within s e ∧ (β : WithTop ℝ) < e := by
    constructor
    · rintro ⟨s', e', hs, h2⟩
      obtain ⟨s, e, h3, rfl, -⟩ := mirror_seen hs
      exact ⟨s, e, h3, flipEnd_lt.1 h2⟩
    · rintro ⟨s, e, hs, h2⟩
      exact ⟨flipEnd e, flipStart s, by unfold mirror; rw [hs], flipEnd_lt.2 h2⟩
  have h2 := (not_congr (special_mirror (β := β) (row := row))).and h1
  split_ifs with h3 h4 h4
  · show row.w / smin (mirror (mirror row)) = _; rw [mirror_mirror]
  · exact absurd (h2.1 h3) h4
  · exact absurd (h2.2 h4) h3
  · rfl

/-- **Theorem 10 (b)** of uniform_any.rst, the mirror image: a range and its window both begin at `β`, and the box is `a₁ ≤ a ≤ a₂`, `β < b ≤ b₂`. -/
theorem below_start_limit' {α β a₁ a₂ b₂ : ℝ} {wmax smin : Row → ℝ} (h : Data rows α β) (he : BeginsWithWindow rows β)
    (hW : ∀ row ∈ rows, ¬Special' β row → (b₂ : WithTop ℝ) ≤ row.r → ∀ a b, a₁ ≤ a → a ≤ a₂ → β < b → b ≤ b₂ → len a b row.t row.r ≤ wmax row)
    (hS : ∀ row ∈ rows, ¬Special' β row → ∀ s e, row.seen = .within s e → (β : WithTop ℝ) < e → 0 < smin row ∧ ∀ a b, a₁ ≤ a → a ≤ a₂ → β < b → b ≤ b₂ → smin row ≤ len a b s e)
    (hsum : (rows.map (loss' β smin)).sum < (rows.map (gain' β b₂ wmax)).sum)
    (ha1 : a₁ ≤ a) (ha2 : a ≤ a₂) (hbβ : β < b) (hb : b ≤ b₂) (hpos : 0 < lik rows a b) :
    ∃ L, Tendsto (fun b' => lik rows a b') (𝓝[>] β) (𝓝 L) ∧ IsLimit rows α β (L : EReal) ∧ lik rows a b < L := by
  have hα : a ≤ α := by
    by_contra hn
    rw [lik_out h fun h2 => hn h2.1] at hpos
    exact lt_irrefl _ hpos
  have haβ : a < β := hα.trans_lt h.lt
  have hab : a < b := haβ.trans hbβ
  have sp := share_pos_of' (fun row hrow => fair_of_legal (h.legal row hrow)) hab hpos
  have rises := start_rises (rows := rows.map mirror) (a := -b) (b := -a) (α := -β) (a₁ := -b₂) (wmax := fun q => wmax (mirror q)) (smin := fun q => smin (mirror q))
    ?_ (by linarith) (by linarith) (by linarith) ?_ ?_ ?_ ?_ ?_ ?_ (by rw [lik_mirror]; exact hpos)
  · obtain ⟨L, h1, h2⟩ := rises
    rw [lik_mirror] at h2
    have h3 : Tendsto (fun b' => lik rows a b') (𝓝[>] β) (𝓝 L) := by
      have hneg : Tendsto (fun b' : ℝ => -b') (𝓝[>] β) (𝓝[<] (-β)) :=
        tendsto_nhdsWithin_iff.2 ⟨(continuous_neg.tendsto β).mono_left nhdsWithin_le_nhds, by
          filter_upwards [self_mem_nhdsWithin] with b' hb'; exact neg_lt_neg (mem_Ioi.1 hb')⟩
      exact (h1.comp hneg).congr fun b' => lik_mirror rows a b'
    have pos : ∀ n : ℕ, 0 < (b - β) / ((n:ℝ) + 1) := fun n => div_pos (sub_pos.2 hbβ) (by positivity)
    have lim : Tendsto (fun n : ℕ => β + (b - β) / ((n:ℝ) + 1)) atTop (𝓝 β) := by simpa using (div_succ_tendsto (b - β)).const_add β
    refine ⟨L, h3, ⟨fun _ => a, fun n => β + (b - β) / (n + 1), fun n => by linarith [pos n], Or.inr (Or.inr ⟨he, lim⟩), ?_⟩, h2⟩
    exact (continuous_coe_real_ereal.tendsto _).comp (h3.comp (tendsto_nhdsWithin_iff.2 ⟨lim, Eventually.of_forall fun n => lt_add_of_pos_right β (pos n)⟩))
  · intro row' hrow'
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hrow'
    exact fair_mirror (fair_of_legal (h.legal q hq))
  · intro row' hrow' x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hrow'
    have hl := h.legal q hq
    obtain ⟨seen, t, r, w⟩ := q
    cases seen with
    | failedAt y =>
      have hx : -y = x := Seen.failedAt.inj hx
      have := (known_ge h hq).2
      linarith
    | within s e => simp [mirror] at hx
  · intro row' hrow' hs
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hrow'
    rw [special_mirror] at hs
    show 0 < len (-β) (-a) (flipEnd q.r) (flipStart q.t)
    rw [len_flip]
    -- the window begins before `β`
    obtain ⟨W0, W1, -⟩ := lens_of_share hab (sp q hq)
    have hl := h.legal q hq
    have ht : q.t < (β : WithBot ℝ) := by
      obtain ⟨seen, t, r, w⟩ := q
      cases seen with
      | failedAt x => exact hl.2.1.trans_le (WithBot.coe_le_coe.2 (known_ge h hq).2)
      | within s e =>
        refine lt_of_le_of_ne (hl.2.1.trans (start_le h hq)) fun h3 => ?_
        have h3 : t = (β : WithBot ℝ) := h3
        have h4 : s = (β : WithBot ℝ) := le_antisymm (start_le h hq) (h3 ▸ hl.2.1)
        exact hs ⟨⟨e, by rw [h4]⟩, h3⟩
    have k := len_pos_iff.1 W0
    have hu : lower a q.t < β := lower_lt_of_lt haβ ht
    rw [len_pos_iff]
    generalize q.r = r at k ⊢
    induction r with
    | top => exact hu
    | coe r => exact lt_min hu (k.trans_le (min_le_right _ _))
  · intro row' hrow' hs s' e' hx hlt
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hrow'
    rw [special_mirror] at hs
    obtain ⟨s, e, h3, rfl, rfl⟩ := mirror_seen hx
    obtain ⟨m1, m2⟩ := hS q hq hs s e h3 (flipEnd_lt.1 hlt)
    simp only [mirror_mirror]
    refine ⟨m1, fun a' g1 g2 => ?_⟩
    have := m2 a (-a') ha1 ha2 (by linarith) (by linarith)
    rwa [← len_flip, neg_neg] at this
  · intro row' hrow' hs ht
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hrow'
    rw [special_mirror] at hs
    simp only [mirror_mirror]
    show len (-b) (-a) (flipEnd q.r) (flipStart q.t) ≤ _
    rw [len_flip]
    exact hW q hq hs (flipEnd_le_iff.1 ht) a b ha1 ha2 hbβ hb
  · rw [List.map_map, List.map_map]
    have e1 : (loss (-β) (fun q => smin (mirror q)) ∘ mirror) = loss' β smin := funext fun row => loss_mirror row
    have e2 : (gain (-β) (-b₂) (fun q => wmax (mirror q)) ∘ mirror) = gain' β b₂ wmax := funext fun row => gain_mirror row
    rw [e1, e2]; exact hsum
  · intro row' hrow' _ s' hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hrow'
    obtain ⟨s, e, h3, rfl, h4⟩ := mirror_seen hx
    have h5 : s = (β : WithBot ℝ) := flipStart_eq.1 h4.symm
    have := (h.legal q hq).2
    rw [h3] at this
    exact flipEnd_lt.2 (proper_iff' this.2.2.1 h5)

end Surpyval.UniformAnyMirror

#print axioms Surpyval.UniformAnyMirror.below_far_limit'
#print axioms Surpyval.UniformAnyMirror.below_start_limit'
