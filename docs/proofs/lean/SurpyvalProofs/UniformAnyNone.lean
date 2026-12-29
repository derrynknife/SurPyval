import SurpyvalProofs.UniformAnyRays

/-!
# The Uniform for any data: when there is no best answer

**Theorem 10** of `docs/proofs/uniform_any.rst`.

* (a) `below_far_limit`: if every unit whose window does not end is still running, one of them at an age after `α`, every law with `b` at or beyond all ends and known ages is below the limit of the likelihood for `b → ∞` with its own `a`.
* (b) `below_start_limit`: if some range and its window both end at `α`, and on a box next to `a = α` the slopes add up as the page asks, every law in the box is below the limit for `a → α` with its own `b`.
* (a), (b) in the mirror: `below_far_limit'`, `below_start_limit'`.
* (c) `none_best`: if every law is below some limit of the three kinds, there is no best answer.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyNone

open UniformAnyDefinitions UniformAnyLines UniformAnyLimits UniformAnyCeiling UniformAnyRays UniformAnyOneAge

variable {rows : List Row} {a b : ℝ}

/-- A weight above 0, and a range inside its window. (Less than `Row.Legal`, and the same in the mirror.) -/
def Fair (row : Row) : Prop := 0 < row.w ∧ ∀ s e, row.seen = .within s e → row.t ≤ s ∧ e ≤ row.r

lemma fair_of_legal {row : Row} (h : row.Legal) : Fair row := ⟨h.1, (sound_of_legal h).2⟩

/-! ## Products -/

lemma share_pos_of' (hf : ∀ row ∈ rows, Fair row) (hab : a < b) (h : 0 < lik rows a b) : ∀ row ∈ rows, 0 < row.share a b := by
  intro row hrow
  refine (share_nonneg hab row).lt_of_ne fun h2 => h.ne' ?_
  exact List.prod_eq_zero (List.mem_map.2 ⟨row, hrow, by rw [← h2, zero_rpow (hf row hrow).1.ne']⟩)

/-- What a share above 0 says of the lengths. -/
lemma lens_of_share (_hab : a < b) {row : Row} (h : 0 < row.share a b) :
    0 < len a b row.t row.r ∧ (∀ x, row.seen = .failedAt x → (a ≤ x ∧ x ≤ b)) ∧ ∀ s e, row.seen = .within s e → 0 < len a b s e := by
  have hw : 0 < len a b row.t row.r := by
    refine (len_nonneg _ _ _ _).lt_of_ne fun h1 => ?_
    rw [Row.share, UniformAnyDefinitions.chance, ← h1, zero_div, div_zero] at h
    exact lt_irrefl _ h
  refine ⟨hw, fun x hx => ?_, fun s e hs => ?_⟩
  · by_contra hn
    rw [share_eq_zero (by rw [Row.Possible, hx]; exact hn)] at h
    exact lt_irrefl _ h
  · by_contra hn
    rw [share_eq_zero (by rw [Row.Possible, hs]; exact hn)] at h
    exact lt_irrefl _ h

lemma share_known {row : Row} {x : ℝ} (hx : row.seen = .failedAt x) (hab : a < b) (h : a ≤ x ∧ x ≤ b) : row.share a b = 1 / len a b row.t row.r := by
  obtain ⟨seen, t, r, w⟩ := row
  obtain rfl : seen = .failedAt x := hx
  exact share_failedAt hab h

lemma share_range {row : Row} {s : WithBot ℝ} {e : WithTop ℝ} (hs : row.seen = .within s e) (hab : a < b) : row.share a b = len a b s e / len a b row.t row.r := by
  obtain ⟨seen, t, r, w⟩ := row
  obtain rfl : seen = .within s e := hs
  exact share_within hab

lemma prod_tendsto {ι : Type*} {l : Filter ι} {f : ι → Row → ℝ} {σ : Row → ℝ} (hf : ∀ row ∈ rows, Fair row) (h : ∀ row ∈ rows, Tendsto (fun i => f i row) l (𝓝 (σ row))) :
    Tendsto (fun i => (rows.map fun row => f i row ^ row.w).prod) l (𝓝 (rows.map fun row => σ row ^ row.w).prod) := by
  induction rows with
  | nil => simpa using tendsto_const_nhds
  | cons r q ih =>
    simp only [List.map_cons, List.prod_cons]
    exact ((h r (by simp)).rpow_const (Or.inr (hf r (by simp)).1.le)).mul (ih (fun p hp => hf p (by simp [hp])) fun p hp => h p (by simp [hp]))

lemma prod_strict {f g : Row → ℝ} {l : List Row} (hw : ∀ row ∈ l, 0 < row.w) (h0 : ∀ row ∈ l, 0 < f row) (h : ∀ row ∈ l, f row ≤ g row) (h' : ∃ row ∈ l, f row < g row) :
    (l.map fun row => f row ^ row.w).prod < (l.map fun row => g row ^ row.w).prod := by
  induction l with
  | nil => simp at h'
  | cons r l ih =>
    have k : ∀ q : List Row, (∀ row ∈ q, 0 < row.w ∧ 0 < f row ∧ f row ≤ g row) → 0 < (q.map fun row => f row ^ row.w).prod ∧
        (q.map fun row => f row ^ row.w).prod ≤ (q.map fun row => g row ^ row.w).prod := by
      intro q hq
      refine ⟨List.prod_pos fun z hz => ?_, UniformAnyRunning.prod_le (fun row hrow => rpow_nonneg (hq row hrow).2.1.le _) fun row hrow =>
        rpow_le_rpow (hq row hrow).2.1.le (hq row hrow).2.2 (hq row hrow).1.le⟩
      obtain ⟨row, hrow, rfl⟩ := List.mem_map.1 hz
      exact rpow_pos_of_pos (hq row hrow).2.1 _
    obtain ⟨p1, p2⟩ := k l fun row hrow => ⟨hw row (by simp [hrow]), h0 row (by simp [hrow]), h row (by simp [hrow])⟩
    have r0 := h0 r (by simp)
    have rw0 := hw r (by simp)
    simp only [List.map_cons, List.prod_cons]
    obtain ⟨q, hq, hlt⟩ := h'
    rcases List.mem_cons.1 hq with rfl | hq
    · exact mul_lt_mul (rpow_lt_rpow r0.le hlt rw0) p2 p1 (rpow_nonneg (r0.le.trans hlt.le) _)
    · have := ih (fun row hrow => hw row (by simp [hrow])) (fun row hrow => h0 row (by simp [hrow])) (fun row hrow => h row (by simp [hrow])) ⟨q, hq, hlt⟩
      exact mul_lt_mul' (rpow_le_rpow r0.le (h r (by simp)) rw0.le) this p1.le (rpow_pos_of_pos (r0.trans_le (h r (by simp))) _)

/-! ## (a) -/

/-- Where every unit whose window does not end is still running, and one of them came to an age after `a`, a law with `b` beyond every end is below its limit for `b → ∞`. -/
lemma far_rises {B : ℝ} (hf : ∀ row ∈ rows, Fair row) (hE : ∀ row ∈ rows, EndsBy B row) (hab : a < b) (hB : B ≤ b)
    (ho : ∀ row ∈ rows, row.r = ⊤ → ∃ s, row.seen = .within s ⊤) (h1 : ∃ row ∈ rows, row.r = ⊤ ∧ ∃ s : ℝ, row.seen = .within (s : WithBot ℝ) ⊤ ∧ a < s ∧ row.t < (s : WithBot ℝ))
    (hpos : 0 < lik rows a b) : ∃ L, Tendsto (fun b' => lik rows a b') atTop (𝓝 L) ∧ lik rows a b < L := by
  classical
  have sp := share_pos_of' hf hab hpos
  set σ : Row → ℝ := fun row => if row.r = ⊤ then 1 else row.share a b with hσ
  have lim : ∀ row ∈ rows, Tendsto (fun b' => row.share a b') atTop (𝓝 (σ row)) := by
    intro row hrow
    obtain ⟨k1, k2, k3⟩ := lens_of_share hab (sp row hrow)
    by_cases hr : row.r = ⊤
    · obtain ⟨s, hs⟩ := ho row hrow hr
      simp only [hσ, hr, ite_true]
      have h2 : ∀ᶠ b' in atTop, row.share a b' = 1 + (lower a row.t - lower a s) / (b' - lower a row.t) := by
        filter_upwards [eventually_gt_atTop a, eventually_gt_atTop (lower a s), eventually_gt_atTop (lower a row.t)] with b' g1 g2 g3
        rw [share_range hs g1, hr, len_eq (show lower a s ≤ upper b' ⊤ from g2.le), len_eq (show lower a row.t ≤ upper b' ⊤ from g3.le)]
        show (b' - lower a s) / (b' - lower a row.t) = _
        have : b' - lower a row.t ≠ 0 := (sub_pos.2 g3).ne'
        field_simp; ring
      refine Tendsto.congr' (h2.mono fun _ h => h.symm) ?_
      have h3 : Tendsto (fun b' : ℝ => (lower a row.t - lower a s) / (b' - lower a row.t)) atTop (𝓝 0) :=
        Tendsto.div_atTop tendsto_const_nhds (tendsto_atTop_add_const_right atTop (-lower a row.t) tendsto_id)
      simpa using h3.const_add 1
    · simp only [hσ, hr, ite_false]
      have hr' : ∃ r : ℝ, row.r = (r : WithTop ℝ) := by
        generalize row.r = r at hr
        induction r with
        | top => exact (hr rfl).elim
        | coe r => exact ⟨r, rfl⟩
      obtain ⟨r, hr'⟩ := hr'
      have same : ∀ e : ℝ, e ≤ B → ∀ b' ≥ b, ∀ s, len a b' s (e : WithTop ℝ) = len a b s (e : WithTop ℝ) := by
        intro e he b' hb' s
        have : upper b' (e : WithTop ℝ) = upper b (e : WithTop ℝ) := by
          show min b' e = min b e
          rw [min_eq_right (by linarith), min_eq_right (by linarith)]
        rw [len, len, this]
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_ge_atTop b] with b' hb'
      have hab' : a < b' := by linarith
      have e1 : len a b' row.t row.r = len a b row.t row.r := by rw [hr']; exact same r ((hE row hrow).1 r hr') b' hb' _
      cases hs : row.seen with
      | failedAt x =>
        obtain ⟨x1, x2⟩ := k2 x hs
        rw [share_known hs hab ⟨x1, x2⟩, share_known hs hab' ⟨x1, by linarith⟩, e1]
      | within s e =>
        obtain ⟨x, rfl⟩ := has_end ⟨(hf row hrow).1.le, (hf row hrow).2⟩ hr' hs
        rw [share_range hs hab, share_range hs hab', e1, same x ((hE row hrow).2 s x hs) b' hb']
  have le1 : ∀ row ∈ rows, row.share a b ≤ σ row := by
    intro row hrow
    by_cases hr : row.r = ⊤
    · obtain ⟨s, hs⟩ := ho row hrow hr
      simp only [hσ, hr, ite_true]
      obtain ⟨k1, -, -⟩ := lens_of_share hab (sp row hrow)
      obtain ⟨g1, g2⟩ := (hf row hrow).2 _ _ hs
      rw [share_range hs hab]; exact div_le_one_of_le₀ (len_mono g1 g2) k1.le
    · simp only [hσ, hr, ite_false]; exact le_rfl
  refine ⟨_, prod_tendsto hf lim, ?_⟩
  refine prod_strict (fun row hrow => (hf row hrow).1) sp le1 ?_
  obtain ⟨row, hrow, hr, s, hs, h2, h3⟩ := h1
  refine ⟨row, hrow, ?_⟩
  obtain ⟨k1, -, k3⟩ := lens_of_share hab (sp row hrow)
  have k4 := len_pos_iff.1 (k3 _ _ hs)
  simp only [hσ, hr, ite_true]
  rw [hr] at k1
  rw [share_range hs hab, hr, div_lt_one k1, len_eq k4.le, len_eq (len_pos_iff.1 k1).le]
  have h5 : lower a (s : WithBot ℝ) = s := max_eq_right h2.le
  have h4 : lower a row.t < s := lower_lt_of_after h3 h2
  rw [h5]; linarith

/-- **Theorem 10 (a)** of uniform_any.rst. Let every unit whose window does not end be still running, and one of them came to an age after `α`. Then every law with `b` at or beyond all ends and known ages is below the limit of the likelihood for `b → ∞` with its own `a`. -/
theorem below_far_limit {α β B : ℝ} (h : Data rows α β) (hE : ∀ row ∈ rows, EndsBy B row) (ho : ∀ row ∈ rows, row.r = ⊤ → ∃ s, row.seen = .within s ⊤)
    (h1 : ∃ row ∈ rows, row.r = ⊤ ∧ ∃ s : ℝ, row.seen = .within (s : WithBot ℝ) ⊤ ∧ α < s) (hab : a < b) (hB : B ≤ b) (hpos : 0 < lik rows a b) :
    ∃ L, Tendsto (fun b' => lik rows a b') atTop (𝓝 L) ∧ IsLimit rows α β (L : EReal) ∧ lik rows a b < L := by
  have ha : a ≤ α := by
    by_contra hn
    rw [lik_out h fun h2 => hn h2.1] at hpos
    exact lt_irrefl _ hpos
  obtain ⟨row, hrow, hr, s, hs, h2⟩ := h1
  have ht : row.t < (s : WithBot ℝ) := by
    have := (h.legal row hrow).2
    rw [hs] at this
    refine this.2.2.2.resolve_right ?_
    rw [hr]; exact lt_irrefl _
  obtain ⟨L, h3, h4⟩ := far_rises (fun row hrow => fair_of_legal (h.legal row hrow)) hE hab hB ho ⟨row, hrow, hr, s, hs, by linarith, ht⟩ hpos
  refine ⟨L, h3, ⟨fun _ => a, fun n => b + n, fun n => by have : (0:ℝ) ≤ n := n.cast_nonneg; linarith, Or.inl (Or.inl ?_), ?_⟩, h4⟩
  · exact tendsto_atTop_add_const_left _ _ tendsto_natCast_atTop_atTop
  · exact (continuous_coe_real_ereal.tendsto _).comp (h3.comp (tendsto_atTop_add_const_left _ _ tendsto_natCast_atTop_atTop))

/-! ## (b) -/

/-- A range that ends at `α`, where its window ends too. -/
def Special (α : ℝ) (row : Row) : Prop := (∃ s, row.seen = .within s (α : WithTop ℝ)) ∧ row.r = (α : WithTop ℝ)

open Classical in
/-- The slope that the window of a row gives at least: `w / (greatest length)` where the window begins at `a₁` or before. -/
noncomputable def gain (α a₁ : ℝ) (wmax : Row → ℝ) (row : Row) : ℝ := if ¬Special α row ∧ row.t ≤ (a₁ : WithBot ℝ) then row.w / wmax row else 0

open Classical in
/-- The slope that a range takes at most: `w / (least length)` where it begins before `α`. -/
noncomputable def loss (α : ℝ) (smin : Row → ℝ) (row : Row) : ℝ := if ¬Special α row ∧ ∃ s e, row.seen = .within s e ∧ s < (α : WithBot ℝ) then row.w / smin row else 0

lemma log_drop {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : (x - y) / x ≤ log x - log y := by
  have := log_le_sub_one_of_pos (div_pos hy hx)
  rw [log_div hy.ne' hx.ne'] at this
  have e : (x - y) / x = 1 - y / x := by field_simp
  rw [e]; linarith

lemma div_succ_tendsto (x : ℝ) : Tendsto (fun n : ℕ => x / ((n : ℝ) + 1)) atTop (𝓝 0) := by
  have := (tendsto_const_div_atTop_nhds_zero_nat x).comp (tendsto_add_atTop_nat 1)
  refine this.congr fun n => ?_
  simp [Function.comp]

/-- The limit and the rise for `a → α` from below. -/
lemma start_rises {α a₁ : ℝ} {wmax smin : Row → ℝ} (hf : ∀ row ∈ rows, Fair row) (ha1 : a₁ ≤ a) (haα : a < α) (hαb : α < b)
    (hk : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → α ≤ x)
    (hW : ∀ row ∈ rows, ¬Special α row → 0 < len α b row.t row.r)
    (hS : ∀ row ∈ rows, ¬Special α row → ∀ s e, row.seen = .within s e → s < (α : WithBot ℝ) → 0 < smin row ∧ ∀ a', a ≤ a' → a' < α → smin row ≤ len a' b s e)
    (hw : ∀ row ∈ rows, ¬Special α row → row.t ≤ (a₁ : WithBot ℝ) → len a b row.t row.r ≤ wmax row)
    (hsum : (rows.map (loss α smin)).sum < (rows.map (gain α a₁ wmax)).sum) (hsp : ∀ row ∈ rows, Special α row → ∀ s, row.seen = .within s (α : WithTop ℝ) → s < (α : WithBot ℝ))
    (hpos : 0 < lik rows a b) : ∃ L, Tendsto (fun a' => lik rows a' b) (𝓝[<] α) (𝓝 L) ∧ lik rows a b < L := by
  classical
  have hab : a < b := haα.trans hαb
  have sp := share_pos_of' hf hab hpos
  -- lengths near `α`
  have near : ∀ᶠ a' in 𝓝[<] α, a < a' ∧ a' < α := (eventually_nhdsWithin_of_eventually_nhds (lt_mem_nhds haα)).and self_mem_nhdsWithin
  have clen : ∀ s e, Tendsto (fun a' => len a' b s e) (𝓝[<] α) (𝓝 (len α b s e)) := fun s e =>
    (((len_continuous₂ s e).comp (Continuous.prodMk_left b)).tendsto α).mono_left nhdsWithin_le_nhds
  -- a range that is no special one keeps a length above 0
  have Spos : ∀ row ∈ rows, ¬Special α row → ∀ s e, row.seen = .within s e → 0 < len α b s e ∧ ∀ a', a ≤ a' → a' < α → 0 < len a' b s e := by
    intro row hrow hn s e hs
    by_cases hsα : s < (α : WithBot ℝ)
    · obtain ⟨m1, m2⟩ := hS row hrow hn s e hs hsα
      refine ⟨m1.trans_le (ge_of_tendsto (clen s e) ?_), fun a' h1 h2 => m1.trans_le (m2 a' h1 h2)⟩
      filter_upwards [near] with a' h1; exact m2 a' h1.1.le h1.2
    · have k := (lens_of_share hab (sp row hrow)).2.2 s e hs
      have same : ∀ a', a' ≤ α → len a' b s e = len α b s e := by
        intro a' h1
        have : ∀ c, c ≤ α → lower c s = s.unbotD 0 := by
          intro c hc
          induction s with
          | bot => exact (hsα (WithBot.bot_lt_coe α)).elim
          | coe s => exact max_eq_right (hc.trans (WithBot.coe_le_coe.1 (not_lt.1 hsα)))
        rw [len, len, this a' h1, this α le_rfl]
      have k' : 0 < len α b s e := by rw [← same a haα.le]; exact k
      exact ⟨k', fun a' _ h2 => by rw [same a' h2.le]; exact k'⟩
  -- a special row
  have special : ∀ row ∈ rows, Special α row → ∃ s, row.seen = .within s (α : WithTop ℝ) ∧ row.t ≤ s ∧ s < (α : WithBot ℝ) ∧
      ∀ a', a' < α → row.share a' b = (α - lower a' s) / (α - lower a' row.t) := by
    intro row hrow hs
    obtain ⟨⟨s, h1⟩, h2⟩ := hs
    have h3 := hsp row hrow ⟨⟨s, h1⟩, h2⟩ s h1
    have h4 := ((hf row hrow).2 _ _ h1).1
    refine ⟨s, h1, h4, h3, fun a' ha' => ?_⟩
    have u : upper b (α : WithTop ℝ) = α := min_eq_right hαb.le
    have l1 : lower a' s < α := lower_lt_of_after h3 ha'
    have l2 : lower a' row.t < α := lower_lt_of_after (h4.trans_lt h3) ha'
    rw [share_range h1 (ha'.trans hαb), h2, len_eq (by rw [u]; exact l1.le), len_eq (by rw [u]; exact l2.le), u]
  set σ : Row → ℝ := fun row => if Special α row then 1 else row.share α b with hσ
  have lim : ∀ row ∈ rows, Tendsto (fun a' => row.share a' b) (𝓝[<] α) (𝓝 (σ row)) := by
    intro row hrow
    by_cases hs : Special α row
    · simp only [hσ, hs, ite_true]
      obtain ⟨s, h1, h2, h3, h4⟩ := special row hrow hs
      obtain ⟨c, hc1, hc2⟩ : ∃ c : ℝ, c < α ∧ s ≤ (c : WithBot ℝ) := by
        induction s with
        | bot => exact ⟨α - 1, by linarith, bot_le⟩
        | coe s => exact ⟨s, WithBot.coe_lt_coe.1 h3, le_rfl⟩
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [near, eventually_nhdsWithin_of_eventually_nhds (lt_mem_nhds hc1)] with a' h5 h6
      have low : ∀ q : WithBot ℝ, q ≤ (c : WithBot ℝ) → lower a' q = a' := by
        intro q hq
        induction q with
        | bot => rfl
        | coe q => exact max_eq_left ((WithBot.coe_le_coe.1 hq).trans h6.le)
      rw [h4 a' h5.2, low s hc2, low _ (h2.trans hc2), div_self (sub_pos.2 h5.2).ne']
    · simp only [hσ, hs, ite_false]
      have w0 := hW row hrow hs
      cases hx : row.seen with
      | failedAt x =>
        have x1 := hk row hrow x hx
        have x2 := ((lens_of_share hab (sp row hrow)).2.1 x hx).2
        rw [share_known hx hαb ⟨x1, x2⟩]
        refine Tendsto.congr' ?_ (tendsto_const_nhds.div (clen _ _) w0.ne')
        filter_upwards [near] with a' h5
        exact (share_known hx (h5.2.trans hαb) ⟨by linarith [h5.2], x2⟩).symm
      | within s e =>
        rw [share_range hx hαb]
        refine Tendsto.congr' ?_ ((clen _ _).div (clen _ _) w0.ne')
        filter_upwards [near] with a' h5
        exact (share_range hx (h5.2.trans hαb)).symm
  refine ⟨_, prod_tendsto hf lim, ?_⟩
  set c := (rows.map (gain α a₁ wmax)).sum - (rows.map (loss α smin)).sum with hc
  have c0 : 0 < c := sub_pos.2 hsum
  -- each row on the way from `a` to `a'`
  have step : ∀ a', a < a' → a' < α → (∀ row ∈ rows, 0 < row.share a' b) ∧
      ∀ row ∈ rows, row.w * log (row.share a b) + (a' - a) * (gain α a₁ wmax row - loss α smin row) ≤ row.w * log (row.share a' b) := by
    intro a' h1 h2
    have hab' : a' < b := h2.trans hαb
    have each : ∀ row ∈ rows, 0 < row.share a' b ∧ row.w * log (row.share a b) + (a' - a) * (gain α a₁ wmax row - loss α smin row) ≤ row.w * log (row.share a' b) := by
      intro row hrow
      have w0 := (hf row hrow).1
      by_cases hs : Special α row
      · obtain ⟨s, k1, k2, k3, k4⟩ := special row hrow hs
        have g0 : gain α a₁ wmax row = 0 := by simp [gain, hs]
        have l0 : loss α smin row = 0 := by simp [loss, hs]
        have p1 : lower a' s < α := lower_lt_of_after k3 h2
        have p2 : lower a' row.t < α := lower_lt_of_after (k2.trans_lt k3) h2
        have p3 : lower a row.t < α := lower_lt_of_after (k2.trans_lt k3) haα
        have pos' : 0 < row.share a' b := by rw [k4 a' h2]; exact div_pos (sub_pos.2 p1) (sub_pos.2 p2)
        refine ⟨pos', ?_⟩
        rw [g0, l0, sub_self, mul_zero, add_zero]
        refine mul_le_mul_of_nonneg_left (log_le_log (sp row hrow) ?_) w0.le
        rw [k4 a haα, k4 a' h2]
        have t1 := lower_mono h1.le row.t
        have t2 : lower a row.t ≤ lower a s := lower_mono_right a k2
        by_cases h3 : lower a' s = a'
        · have h4 : lower a' row.t = a' := le_antisymm ((lower_mono_right a' k2).trans h3.le) (le_lower _ _)
          rw [h3, h4, div_self (sub_pos.2 h2).ne']
          exact div_le_one_of_le₀ (by linarith) (by linarith)
        · have h4 : lower a' s = lower a s := by
            induction s with
            | bot => exact (h3 rfl).elim
            | coe s =>
              have h5 : a' < s := by
                by_contra h6
                exact h3 (max_eq_left (not_lt.1 h6))
              show max a' s = max a s
              rw [max_eq_right h5.le, max_eq_right (h1.trans h5).le]
          rw [h4] at p1 ⊢
          exact div_le_div_of_nonneg_left (by linarith) (by linarith) (by linarith)
      · -- the window
        have W0 := (lens_of_share hab (sp row hrow)).1
        have W1 : 0 < len a' b row.t row.r := (hW row hrow hs).trans_le (len_anti h2.le le_rfl _ _)
        have partW : (a' - a) * gain α a₁ wmax row ≤ row.w * (log (len a b row.t row.r) - log (len a' b row.t row.r)) := by
          by_cases ht : row.t ≤ (a₁ : WithBot ℝ)
          · have g0 : gain α a₁ wmax row = row.w / wmax row := by simp [gain, hs, ht]
            have low : ∀ c, a₁ ≤ c → lower c row.t = c := by
              intro c hc
              generalize row.t = t at ht
              induction t with
              | bot => rfl
              | coe t => exact max_eq_left ((WithBot.coe_le_coe.1 ht).trans hc)
            have d : len a b row.t row.r - len a' b row.t row.r = a' - a := by
              rw [len_eq (len_pos_iff.1 W0).le, len_eq (len_pos_iff.1 W1).le, low a ha1, low a' (ha1.trans h1.le)]; ring
            have k := log_drop W0 W1
            rw [d] at k
            have k2 : (a' - a) / wmax row ≤ (a' - a) / len a b row.t row.r := div_le_div_of_nonneg_left (by linarith) W0 (hw row hrow hs ht)
            rw [g0]
            calc (a' - a) * (row.w / wmax row) = row.w * ((a' - a) / wmax row) := by ring
              _ ≤ _ := mul_le_mul_of_nonneg_left (k2.trans k) w0.le
          · have g0 : gain α a₁ wmax row = 0 := by simp [gain, ht]
            rw [g0, mul_zero]
            exact mul_nonneg w0.le (sub_nonneg.2 (log_le_log W1 (len_anti h1.le le_rfl _ _)))
        cases hx : row.seen with
        | failedAt x =>
          have x1 := hk row hrow x hx
          have x2 := ((lens_of_share hab (sp row hrow)).2.1 x hx)
          have l0 : loss α smin row = 0 := by simp [loss, hx]
          rw [share_known hx hab x2, share_known hx hab' ⟨by linarith, x2.2⟩, one_div, one_div, log_inv, log_inv, l0, sub_zero]
          exact ⟨inv_pos.2 W1, by linarith⟩
        | within s e =>
          have S0 := (lens_of_share hab (sp row hrow)).2.2 s e hx
          have S1 := (Spos row hrow hs s e hx).2 a' h1.le h2
          have partS : -((a' - a) * loss α smin row) ≤ row.w * (log (len a' b s e) - log (len a b s e)) := by
            by_cases hsα : s < (α : WithBot ℝ)
            · have l0 : loss α smin row = row.w / smin row := by simp [loss, hs, hx, hsα]
              obtain ⟨m1, m2⟩ := hS row hrow hs s e hx hsα
              have d : len a b s e - len a' b s e ≤ a' - a := by
                rw [len_eq (len_pos_iff.1 S0).le, len_eq (len_pos_iff.1 S1).le]
                have : lower a' s ≤ lower a s + (a' - a) := by
                  induction s with
                  | bot => show a' ≤ a + (a' - a); linarith
                  | coe s =>
                    show max a' s ≤ max a s + (a' - a)
                    exact max_le (by linarith [le_max_left a s]) (by linarith [le_max_right a s])
                linarith
              have k := log_drop S1 S0
              have k2 : -((a' - a) / smin row) ≤ (len a' b s e - len a b s e) / len a' b s e := by
                have k3 : (a' - a) / len a' b s e ≤ (a' - a) / smin row := div_le_div_of_nonneg_left (by linarith) m1 (m2 a' h1.le h2)
                have k4 : (len a b s e - len a' b s e) / len a' b s e ≤ (a' - a) / len a' b s e := div_le_div_of_nonneg_right d S1.le
                have k5 : (len a' b s e - len a b s e) / len a' b s e = -((len a b s e - len a' b s e) / len a' b s e) := by ring
                rw [k5]; linarith
              rw [l0]
              calc -((a' - a) * (row.w / smin row)) = row.w * -((a' - a) / smin row) := by ring
                _ ≤ _ := mul_le_mul_of_nonneg_left (k2.trans k) w0.le
            · have l0 : loss α smin row = 0 := by
                simp only [loss, hx, ite_eq_right_iff]
                rintro ⟨-, s', e', h3, h4⟩
                obtain ⟨rfl, rfl⟩ := Seen.within.inj h3
                exact (hsα h4).elim
              have same : lower a' s = lower a s := by
                induction s with
                | bot => exact (hsα (WithBot.bot_lt_coe α)).elim
                | coe s =>
                  have h5 : α ≤ s := WithBot.coe_le_coe.1 (not_lt.1 hsα)
                  show max a' s = max a s
                  rw [max_eq_right (by linarith), max_eq_right (by linarith)]
              have : len a' b s e = len a b s e := by rw [len, len, same]
              rw [l0, this]; simp
          rw [share_range hx hab, share_range hx hab', log_div S0.ne' W0.ne', log_div S1.ne' W1.ne']
          exact ⟨div_pos S1 W1, by linarith⟩
    exact ⟨fun row hrow => (each row hrow).1, fun row hrow => (each row hrow).2⟩
  have grow : ∀ a', a < a' → a' < α → lik rows a b * exp ((a' - a) * c) ≤ lik rows a' b := by
    intro a' h1 h2
    obtain ⟨p, q⟩ := step a' h1 h2
    obtain ⟨L1, L2⟩ := log_lik_share p
    have L3 := (log_lik_share sp).2
    rw [← log_le_log_iff (mul_pos hpos (exp_pos _)) L1, log_mul hpos.ne' (exp_pos _).ne', log_exp, L2, L3]
    refine le_trans (le_of_eq ?_) (List.sum_le_sum q)
    rw [hc]
    clear * -
    induction rows with
    | nil => simp
    | cons r l ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; ring
  have l1 : Tendsto (fun a' => lik rows a b * exp ((a' - a) * c)) (𝓝[<] α) (𝓝 (lik rows a b * exp ((α - a) * c))) := by
    have : Continuous fun a' : ℝ => lik rows a b * exp ((a' - a) * c) := by fun_prop
    exact (this.tendsto α).mono_left nhdsWithin_le_nhds
  have l2 : lik rows a b * exp ((α - a) * c) ≤ (rows.map fun row => σ row ^ row.w).prod := by
    refine le_of_tendsto_of_tendsto l1 (prod_tendsto hf lim) ?_
    filter_upwards [near] with a' h5; exact grow a' h5.1 h5.2
  refine lt_of_lt_of_le ?_ l2
  have : 1 < exp ((α - a) * c) := one_lt_exp_iff.2 (mul_pos (sub_pos.2 haα) c0)
  exact lt_mul_of_one_lt_right hpos this

/-- **Theorem 10 (b)** of uniform_any.rst. Let some range and its window both end at `α`. On the box `a₁ ≤ a < α`, `b₁ ≤ b ≤ b₂` let `wmax` be at least the length of each window, and `smin > 0` at most that of each range that begins before `α`. If the sum of `w / wmax` over
the units whose window begins at `a₁` or before is above that of `w / smin` over the ranges that begin before `α`, the ranges that end with their window at `α` in neither, then every law in the box is below the limit of the likelihood for `a → α` with its own `b`. -/
theorem below_start_limit {α β a₁ b₁ b₂ : ℝ} {wmax smin : Row → ℝ} (h : Data rows α β) (he : EndsWithWindow rows α)
    (hW : ∀ row ∈ rows, ¬Special α row → row.t ≤ (a₁ : WithBot ℝ) → ∀ a b, a₁ ≤ a → a < α → b₁ ≤ b → b ≤ b₂ → len a b row.t row.r ≤ wmax row)
    (hS : ∀ row ∈ rows, ¬Special α row → ∀ s e, row.seen = .within s e → s < (α : WithBot ℝ) → 0 < smin row ∧ ∀ a b, a₁ ≤ a → a < α → b₁ ≤ b → b ≤ b₂ → smin row ≤ len a b s e)
    (hsum : (rows.map (loss α smin)).sum < (rows.map (gain α a₁ wmax)).sum)
    (ha : a₁ ≤ a) (haα : a < α) (hb1 : b₁ ≤ b) (hb2 : b ≤ b₂) (hpos : 0 < lik rows a b) :
    ∃ L, Tendsto (fun a' => lik rows a' b) (𝓝[<] α) (𝓝 L) ∧ IsLimit rows α β (L : EReal) ∧ lik rows a b < L := by
  have hβ : β ≤ b := by
    by_contra hn
    rw [lik_out h fun h2 => hn h2.2] at hpos
    exact lt_irrefl _ hpos
  have hαb : α < b := h.lt.trans_le hβ
  have hab : a < b := haα.trans hαb
  have sp := share_pos_of' (fun row hrow => fair_of_legal (h.legal row hrow)) hab hpos
  obtain ⟨L, h1, h2⟩ := start_rises (wmax := wmax) (smin := smin) (fun row hrow => fair_of_legal (h.legal row hrow)) ha haα hαb
    (fun row hrow x hx => by
      obtain ⟨seen, t, r, w⟩ := row
      obtain rfl : seen = .failedAt x := hx
      exact (known_ge h hrow).1)
    (fun row hrow hs => by
      obtain ⟨W0, -, -⟩ := lens_of_share hab (sp row hrow)
      have hl := h.legal row hrow
      have hcl := h.clear row hrow
      have hr : (α : WithTop ℝ) < row.r := by
        obtain ⟨seen, t, r, w⟩ := row
        cases seen with
        | failedAt x =>
          refine lt_of_le_of_ne ((WithTop.coe_le_coe.2 (known_ge h hrow).1).trans hl.2.2) fun h3 => ?_
          have h3 : (α : WithTop ℝ) = r := h3
          have h4 : x ≤ α := WithTop.coe_le_coe.1 (hl.2.2.trans h3.symm.le)
          obtain rfl : x = α := le_antisymm h4 (known_ge h hrow).1
          exact hcl rfl h3.symm
        | within s e =>
          refine lt_of_le_of_ne ((end_ge h hrow).trans hl.2.2.1) fun h3 => ?_
          have h3 : (α : WithTop ℝ) = r := h3
          have h4 : e = (α : WithTop ℝ) := le_antisymm (hl.2.2.1.trans h3.symm.le) (end_ge h hrow)
          exact hs ⟨⟨s, by rw [h4]⟩, h3.symm⟩
      have k := len_pos_iff.1 W0
      have hu := lt_upper_of_lt hαb hr
      rw [len_pos_iff]
      generalize row.t = t at k ⊢
      induction t with
      | bot => exact hu
      | coe t => exact max_lt hu ((le_max_right _ _).trans_lt k))
    (fun row hrow hs s e hx hsα => ⟨(hS row hrow hs s e hx hsα).1, fun a' g1 g2 => (hS row hrow hs s e hx hsα).2 a' b (ha.trans g1) g2 hb1 hb2⟩)
    (fun row hrow hs ht => hW row hrow hs ht a b ha haα hb1 hb2) hsum
    (fun row hrow _ s hx => by
      have := (h.legal row hrow).2
      rw [hx] at this
      exact proper_iff this.2.2.1 rfl) hpos
  refine ⟨L, h1, ⟨fun n => α - (α - a) / (n + 1), fun _ => b, fun n => ?_, Or.inr (Or.inl ⟨he, ?_⟩), ?_⟩, h2⟩
  · have : 0 < (α - a) / ((n:ℝ) + 1) := div_pos (sub_pos.2 haα) (by positivity)
    linarith
  · simpa using (div_succ_tendsto (α - a)).const_sub α
  · refine (continuous_coe_real_ereal.tendsto _).comp (h1.comp (tendsto_nhdsWithin_iff.2 ⟨?_, Eventually.of_forall fun n => ?_⟩))
    · simpa using (div_succ_tendsto (α - a)).const_sub α
    · have : 0 < (α - a) / ((n:ℝ) + 1) := div_pos (sub_pos.2 haα) (by positivity)
      show α - (α - a) / ((n:ℝ) + 1) < α
      linarith

/-! ## (c) -/

/-- The data are possible under a law wide enough. -/
lemma wide_live {α β : ℝ} (h : Data rows α β) : 0 < lik rows (α - 1) (β + 1) := by
  have hab : α - 1 < β + 1 := by linarith [h.lt]
  refine (uniform_log_lik hab h.legal (fun row hrow => ?_) fun row hrow => ?_).1
  · have hl := h.legal row hrow
    obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x => have := known_ge h hrow; exact ⟨by linarith [this.1], by linarith [this.2]⟩
    | within s e =>
      show 0 < len (α - 1) (β + 1) s e
      have e1 := end_ge h hrow
      have s1 := start_le h hrow
      rw [len_pos_iff]
      refine lower_lt_of_lt (lt_upper_of_lt hab ((WithTop.coe_lt_coe.2 (by linarith)).trans_le e1)) ?_
      obtain ⟨y, y1, y2⟩ := hl.2.2.2.1
      induction s with
      | bot => exact WithBot.bot_lt_coe _
      | coe s =>
        refine WithBot.coe_lt_coe.2 (lt_upper_of_lt (by linarith [WithBot.coe_le_coe.1 s1]) ?_)
        exact (WithTop.coe_lt_coe.2 (WithBot.coe_lt_coe.1 y1)).trans_le y2
  · obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x => exact Or.inl (by linarith [(known_ge h hrow).1])
    | within s e => trivial

/-- **Theorem 10 (c)** of uniform_any.rst. If every law under which the data are possible is below some limit of the likelihood of the three kinds of Theorem 5, there is no best answer. -/
theorem none_best {α β : ℝ} (h : Data rows α β) (hall : ∀ a b, a < b → 0 < lik rows a b → ∃ L, IsLimit rows α β L ∧ (lik rows a b : EReal) < L) : ¬∃ a b, IsBest rows a b := by
  intro hB
  obtain ⟨a, b, hab, hl⟩ := (best_iff_above_limits h).1 hB
  rcases (lik_nonneg (rows := rows) hab).lt_or_eq with h0 | h0
  · obtain ⟨L, h1, h2⟩ := hall a b hab h0
    exact absurd (hl L h1) (not_le.2 h2)
  · -- a best answer is a possible one
    obtain ⟨a', b', hB⟩ := hB
    rcases (lik_nonneg (rows := rows) hB.1).lt_or_eq with h3 | h3
    · obtain ⟨L, ⟨x, y, hxy, h4, h5⟩, h2⟩ := hall a' b' hB.1 h3
      exact absurd (le_of_tendsto' h5 fun n => EReal.coe_le_coe_iff.2 (hB.2 _ _ (hxy n))) (not_le.2 h2)
    · exact absurd (wide_live h) (not_lt.2 (h3 ▸ hB.2 _ _ (by linarith [h.lt])))

end Surpyval.UniformAnyNone

#print axioms Surpyval.UniformAnyNone.below_far_limit
#print axioms Surpyval.UniformAnyNone.below_start_limit
#print axioms Surpyval.UniformAnyNone.none_best
