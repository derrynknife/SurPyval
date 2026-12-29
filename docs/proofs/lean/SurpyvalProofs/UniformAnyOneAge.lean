import SurpyvalProofs.UniformAnyThree

/-!
# The Uniform without windows, where one age explains every row

**Theorem 3 (b)** of `docs/proofs/uniform_any.rst`: `α = β`, the age `c`.

* `one_age_no_limit`: with a failure at that age the likelihood has no upper limit.
* `one_age_every_narrow`: without one there is a share `q` such that every narrow enough law with the share `q` before `c` is a best answer.
* `one_age_none_single`: so there are two that differ.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyOneAge

open UniformAnyDefinitions UniformAnyLines UniformAnyNoWindows UniformAnyThree

variable {rows : List Row} {c : ℝ}

/-- Every row allows a failure at `c`. -/
structure At (rows : List Row) (c : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  plain : NoWindows rows
  begins : ∀ row ∈ rows, begin row ≤ (c : EReal)
  stops : ∀ row ∈ rows, (c : EReal) ≤ stop row

lemma at_of (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : alpha rows = beta rows) (hne : alpha rows = c) : At rows c :=
  ⟨hl, hw, beta_le.1 (h ▸ hne).le, le_alpha.1 hne.ge⟩

lemma known_at (A : At rows c) {row : Row} (hrow : row ∈ rows) {x : ℝ} (hx : row.seen = .failedAt x) : x = c := by
  have h1 := A.begins row hrow
  have h2 := A.stops row hrow
  rw [begin, hx] at h1
  rw [stop, hx] at h2
  exact le_antisymm (EReal.coe_le_coe_iff.1 h1) (EReal.coe_le_coe_iff.1 h2)

/-- A law on `[a, b]` about `c` that is narrow enough for a row: its other ends are outside. -/
def Narrow (a b c : ℝ) (row : Row) : Prop :=
  match row.seen with
  | .failedAt _ => True
  | .within s e => (s < (c : WithBot ℝ) → lower a s = a) ∧ ((c : WithTop ℝ) < e → upper b e = b)

/-- From some width on every law about `c` is narrow enough for every row. -/
lemma narrow_near (rows : List Row) (c : ℝ) : ∃ δ > 0, ∀ a b, c - δ ≤ a → b ≤ c + δ → ∀ row ∈ rows, Narrow a b c row := by
  induction rows with
  | nil => exact ⟨1, one_pos, fun _ _ _ _ row hrow => by simp at hrow⟩
  | cons row rest ih =>
    obtain ⟨δ, hδ, h⟩ := ih
    have one : ∃ δ' > 0, ∀ a b, c - δ' ≤ a → b ≤ c + δ' → Narrow a b c row := by
      obtain ⟨seen, t, r, w⟩ := row
      cases seen with
      | failedAt x => exact ⟨1, one_pos, fun _ _ _ _ => trivial⟩
      | within s e =>
        have h1 : ∃ d > 0, ∀ a, c - d ≤ a → s < (c : WithBot ℝ) → lower a s = a := by
          induction s with
          | bot => exact ⟨1, one_pos, fun _ _ _ => rfl⟩
          | coe s =>
            rcases lt_or_ge s c with h3 | h3
            · exact ⟨c - s, sub_pos.2 h3, fun a ha _ => max_eq_left (by linarith)⟩
            · exact ⟨1, one_pos, fun _ _ h4 => absurd (WithBot.coe_lt_coe.1 h4) (not_lt.2 h3)⟩
        have h2 : ∃ d > 0, ∀ b, b ≤ c + d → (c : WithTop ℝ) < e → upper b e = b := by
          induction e with
          | top => exact ⟨1, one_pos, fun _ _ _ => rfl⟩
          | coe e =>
            rcases lt_or_ge c e with h3 | h3
            · exact ⟨e - c, sub_pos.2 h3, fun b hb _ => min_eq_left (by linarith)⟩
            · exact ⟨1, one_pos, fun _ _ h4 => absurd (WithTop.coe_lt_coe.1 h4) (not_lt.2 h3)⟩
        obtain ⟨d1, p1, k1⟩ := h1
        obtain ⟨d2, p2, k2⟩ := h2
        exact ⟨min d1 d2, lt_min p1 p2, fun a b ha hb => ⟨k1 a (by linarith [min_le_left d1 d2]), k2 b (by linarith [min_le_right d1 d2])⟩⟩
    obtain ⟨δ', hδ', h'⟩ := one
    refine ⟨min δ δ', lt_min hδ hδ', fun a b ha hb q hq => ?_⟩
    rcases List.mem_cons.1 hq with rfl | hq
    · exact h' a b (by linarith [min_le_right δ δ']) (by linarith [min_le_right δ δ'])
    · exact h a b (by linarith [min_le_left δ δ']) (by linarith [min_le_left δ δ']) q hq

/-- How a range lies about `c`: it ends there, begins there, or holds it inside. -/
lemma about (A : At rows c) {s : WithBot ℝ} {e : WithTop ℝ} {t : WithBot ℝ} {r : WithTop ℝ} {w : ℝ} (hrow : (⟨.within s e, t, r, w⟩ : Row) ∈ rows) :
    (s < (c : WithBot ℝ) ∧ e = (c : WithTop ℝ)) ∨ (s = (c : WithBot ℝ) ∧ (c : WithTop ℝ) < e) ∨ (s < (c : WithBot ℝ) ∧ (c : WithTop ℝ) < e) := by
  have h1 : s ≤ (c : WithBot ℝ) := by
    have := A.begins _ hrow
    induction s with
    | bot => exact bot_le
    | coe s => exact WithBot.coe_le_coe.2 (EReal.coe_le_coe_iff.1 this)
  have h2 : (c : WithTop ℝ) ≤ e := by
    have := A.stops _ hrow
    induction e with
    | top => exact le_top
    | coe e => exact WithTop.coe_le_coe.2 (EReal.coe_le_coe_iff.1 this)
  have h3 := (A.legal _ hrow).2.2.2.1
  rcases h1.lt_or_eq with h4 | h4 <;> rcases h2.lt_or_eq with h5 | h5
  · exact Or.inr (Or.inr ⟨h4, h5⟩)
  · exact Or.inl ⟨h4, h5.symm⟩
  · exact Or.inr (Or.inl ⟨h4, h5⟩)
  · exfalso
    subst h4
    subst h5
    exact lt_irrefl _ (proper_lt h3)

lemma share_plain_eq (A : At rows c) {a b : ℝ} (hab : a < b) {s : WithBot ℝ} {e : WithTop ℝ} {t : WithBot ℝ} {r : WithTop ℝ} {w : ℝ}
    (hrow : (⟨.within s e, t, r, w⟩ : Row) ∈ rows) : Row.share a b ⟨.within s e, t, r, w⟩ = len a b s e / (b - a) := by
  obtain ⟨rfl, rfl⟩ : t = ⊥ ∧ r = ⊤ := A.plain _ hrow
  rw [share_within hab, len_whole hab.le]

/-- **Theorem 3 (b)** of uniform_any.rst, with a failure at the one age. The likelihood is above every number. -/
theorem one_age_no_limit (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : alpha rows = beta rows) (hk : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (M : ℝ) :
    ∃ a b, a < b ∧ M < lik rows a b := by
  obtain ⟨c, -, hc, -, -, -⟩ := real_ages h.le
  have A := at_of hl hw h hc
  obtain ⟨δ, hδ, hn⟩ := narrow_near rows c
  -- the law on `[c - ε, c + ε]`
  have half : ∀ ε, 0 < ε → ε ≤ δ → ε ≤ 1 / 2 → ∀ row ∈ rows, (1 / 2 : ℝ) ≤ row.share (c - ε) (c + ε) := by
    intro ε h0 h1 h2 row hrow
    have hab : c - ε < c + ε := by linarith
    have hN := hn (c - ε) (c + ε) (by linarith) (by linarith) row hrow
    have hp := A.plain row hrow
    have hwd : c + ε - (c - ε) = 2 * ε := by ring
    obtain ⟨seen, t, r, w⟩ := row
    obtain ⟨rfl, rfl⟩ : t = ⊥ ∧ r = ⊤ := hp
    cases seen with
    | failedAt x =>
      obtain rfl := known_at A hrow rfl
      rw [share_failedAt hab ⟨by linarith, by linarith⟩, len_whole hab.le, hwd]
      exact one_div_le_one_div_of_le (by linarith) (by linarith)
    | within s e =>
      rw [share_plain_eq A hab hrow, hwd, le_div_iff₀ (by linarith)]
      have k : ε ≤ len (c - ε) (c + ε) s e := by
        rcases about A hrow with ⟨h3, h4⟩ | ⟨h3, h4⟩ | ⟨h3, h4⟩
        · subst h4
          rw [len, hN.1 h3, show upper (c + ε) (c : WithTop ℝ) = c from min_eq_right (by linarith)]
          exact le_max_of_le_right (by linarith)
        · subst h3
          rw [len, hN.2 h4, show lower (c - ε) (c : WithBot ℝ) = c from max_eq_right (by linarith)]
          exact le_max_of_le_right (by linarith)
        · rw [len, hN.1 h3, hN.2 h4]
          exact le_max_of_le_right (by linarith)
      linarith
  obtain ⟨row, hrow, x, hx⟩ := hk
  have hw0 := (hl row hrow).1
  obtain ⟨l1, l2, hsplit⟩ := List.append_of_mem hrow
  set κ := ((l1 ++ l2).map fun row : Row => (1 / 2 : ℝ) ^ row.w).prod with hκ
  have κpos : 0 < κ := List.prod_pos fun z hz => by
    obtain ⟨q, -, rfl⟩ := List.mem_map.1 hz
    exact rpow_pos_of_pos (by norm_num) _
  have ev := (tendsto_rpow_atTop hw0).eventually (eventually_gt_atTop (|M| / κ))
  obtain ⟨y, hy, hy1⟩ := (ev.and (eventually_ge_atTop (max 1 (1 / (2 * δ))))).exists
  have y1 : 1 ≤ y := (le_max_left _ _).trans hy1
  have y2 : 1 / (2 * δ) ≤ y := (le_max_right _ _).trans hy1
  have y0 : 0 < y := by linarith
  set ε := 1 / (2 * y) with hε
  have ε0 : 0 < ε := by positivity
  have ε1 : ε ≤ δ := by
    rw [div_le_iff₀ (by positivity)] at y2
    rw [hε, div_le_iff₀ (by positivity)]; linarith
  have ε2 : ε ≤ 1 / 2 := by rw [hε]; exact one_div_le_one_div_of_le (by norm_num) (by linarith)
  have hab : c - ε < c + ε := by linarith
  refine ⟨c - ε, c + ε, hab, ?_⟩
  have own : row.share (c - ε) (c + ε) = y := by
    have hp := A.plain row hrow
    have hxc := known_at A hrow hx
    obtain ⟨seen, t, r, w⟩ := row
    obtain ⟨rfl, rfl⟩ : t = ⊥ ∧ r = ⊤ := hp
    obtain rfl : seen = .failedAt x := hx
    subst hxc
    rw [share_failedAt hab ⟨by linarith, by linarith⟩, len_whole hab.le, hε]
    field_simp; ring
  have rest : κ ≤ ((l1 ++ l2).map fun row => row.share (c - ε) (c + ε) ^ row.w).prod := by
    have hsub : ∀ q ∈ l1 ++ l2, q ∈ rows := by
      intro q hq; rw [hsplit]; simp only [List.mem_append, List.mem_cons] at hq ⊢; tauto
    have gen : ∀ l : List Row, (∀ q ∈ l, q ∈ rows) → 0 ≤ (l.map fun row : Row => (1 / 2 : ℝ) ^ row.w).prod ∧
        (l.map fun row : Row => (1 / 2 : ℝ) ^ row.w).prod ≤ (l.map fun row => row.share (c - ε) (c + ε) ^ row.w).prod := by
      intro l
      induction l with
      | nil => intro _; simp
      | cons r l ih =>
        intro hsub
        obtain ⟨i1, i2⟩ := ih fun q hq => hsub q (by simp [hq])
        simp only [List.map_cons, List.prod_cons]
        have h1 : 0 ≤ (1 / 2 : ℝ) ^ r.w := rpow_nonneg (by norm_num) _
        have h2 := rpow_le_rpow (by norm_num) (half ε ε0 ε1 ε2 r (hsub r (by simp))) (hl r (hsub r (by simp))).1.le
        exact ⟨mul_nonneg h1 i1, mul_le_mul h2 i2 i1 (h1.trans h2)⟩
    exact (gen _ hsub).2
  have e : lik rows (c - ε) (c + ε) = y ^ row.w * ((l1 ++ l2).map fun row => row.share (c - ε) (c + ε) ^ row.w).prod := by
    rw [← own, lik, hsplit]; simp only [List.map_append, List.map_cons, List.prod_append, List.prod_cons]; ring
  rw [e]
  have h1 : |M| < y ^ row.w * κ := (div_lt_iff₀ κpos).1 hy
  exact (le_abs_self M).trans_lt (h1.trans_le (mul_le_mul_of_nonneg_left rest (rpow_nonneg y0.le _)))

/-! ## Without a failure at the age -/

open Classical in
/-- The weight of a row whose range ends at `c`. -/
noncomputable def endsAt (c : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt _ => 0
  | .within _ e => if e = (c : WithTop ℝ) then row.w else 0

open Classical in
/-- The weight of a row whose range begins at `c`. -/
noncomputable def beginsAt (c : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt _ => 0
  | .within s _ => if s = (c : WithBot ℝ) then row.w else 0

/-- The best share before `c`. -/
noncomputable def bestShare (rows : List Row) (c : ℝ) : ℝ := (rows.map (endsAt c)).sum / ((rows.map (endsAt c)).sum + (rows.map (beginsAt c)).sum)

/-- What a row adds where the share `f` fails before `c`, with the other ends out of the way. -/
noncomputable def atShare (c f : ℝ) (row : Row) : ℝ := endsAt c row * log f + beginsAt c row * log (1 - f)

/-- No law gives a row more than its share before `c` allows, and a narrow law gives it that. -/
lemma row_at (A : At rows c) (hk : ∀ row ∈ rows, ∀ x, row.seen ≠ .failedAt x) {row : Row} (hrow : row ∈ rows) {a b : ℝ} (hab : a < b) (ha : a < c) (hb : c < b) :
    (0 < row.share a b → row.w * log (row.share a b) ≤ atShare c ((c - a) / (b - a)) row) ∧
      (Narrow a b c row → 0 < row.share a b ∧ row.w * log (row.share a b) = atShare c ((c - a) / (b - a)) row) := by
  have hd : 0 < b - a := sub_pos.2 hab
  have hw := (A.legal row hrow).1
  have hk' := hk row hrow
  have hf : 1 - (c - a) / (b - a) = (b - c) / (b - a) := by field_simp; ring
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => exact (hk' x rfl).elim
  | within s e =>
    change 0 < w at hw
    rw [share_plain_eq A hab hrow]
    have l1 := le_lower a s
    have l2 := upper_le b e
    rcases about A hrow with ⟨h3, h4⟩ | ⟨h3, h4⟩ | ⟨h3, h4⟩
    · subst h4
      have h5 : s ≠ (c : WithBot ℝ) := h3.ne
      have e1 : atShare c ((c - a) / (b - a)) ⟨.within s (c : WithTop ℝ), t, r, w⟩ = w * log ((c - a) / (b - a)) := by
        simp [atShare, endsAt, beginsAt, h5]
      have hu : upper b (c : WithTop ℝ) = c := min_eq_right hb.le
      rw [e1]
      show (0 < _ → w * _ ≤ _) ∧ (_ → 0 < _ ∧ w * _ = _)
      constructor
      · intro hp
        refine mul_le_mul_of_nonneg_left (log_le_log hp (div_le_div_of_nonneg_right ?_ hd.le)) hw.le
        exact max_le (by linarith) (by rw [hu]; linarith)
      · intro hN
        have : len a b s (c : WithTop ℝ) = c - a := by rw [len, hN.1 h3, hu, max_eq_right (by linarith)]
        rw [this]; exact ⟨div_pos (by linarith) hd, rfl⟩
    · subst h3
      have h5 : e ≠ (c : WithTop ℝ) := h4.ne'
      have e1 : atShare c ((c - a) / (b - a)) ⟨.within (c : WithBot ℝ) e, t, r, w⟩ = w * log ((b - c) / (b - a)) := by
        simp [atShare, endsAt, beginsAt, h5, hf]
      have hu : lower a (c : WithBot ℝ) = c := max_eq_right ha.le
      rw [e1]
      show (0 < _ → w * _ ≤ _) ∧ (_ → 0 < _ ∧ w * _ = _)
      constructor
      · intro hp
        refine mul_le_mul_of_nonneg_left (log_le_log hp (div_le_div_of_nonneg_right ?_ hd.le)) hw.le
        exact max_le (by linarith) (by rw [hu]; linarith)
      · intro hN
        have : len a b (c : WithBot ℝ) e = b - c := by rw [len, hN.2 h4, hu, max_eq_right (by linarith)]
        rw [this]; exact ⟨div_pos (by linarith) hd, rfl⟩
    · have e1 : atShare c ((c - a) / (b - a)) ⟨.within s e, t, r, w⟩ = 0 := by
        simp [atShare, endsAt, beginsAt, h3.ne, h4.ne']
      rw [e1]
      show (0 < _ → w * _ ≤ _) ∧ (_ → 0 < _ ∧ w * _ = _)
      constructor
      · intro hp
        refine mul_nonpos_of_nonneg_of_nonpos hw.le (log_nonpos hp.le ((div_le_one hd).2 ?_))
        exact max_le hd.le (by linarith)
      · intro hN
        have : len a b s e = b - a := by rw [len, hN.1 h3, hN.2 h4, max_eq_right hd.le]
        rw [this, div_self hd.ne', log_one, mul_zero]; exact ⟨one_pos, rfl⟩

lemma log_lik_share {a b : ℝ} (h : ∀ row ∈ rows, 0 < row.share a b) : 0 < lik rows a b ∧ log (lik rows a b) = (rows.map fun row => row.w * log (row.share a b)).sum := by
  induction rows with
  | nil => simp [lik]
  | cons row rest ih =>
    obtain ⟨h1, h2⟩ := ih fun q hq => h q (by simp [hq])
    have hr := h row (by simp)
    have e1 : lik (row :: rest) a b = row.share a b ^ row.w * lik rest a b := by simp [lik]
    rw [e1]
    refine ⟨mul_pos (rpow_pos_of_pos hr _) h1, ?_⟩
    rw [log_mul (rpow_pos_of_pos hr _).ne' h1.ne', log_rpow hr, h2]; simp

/-- **Theorem 3 (b)** of uniform_any.rst, without a failure at the one age `c`. There is a share `q` between 0 and 1 so that every narrow enough law with the share `q` before `c` is a best answer. -/
theorem one_age_every_narrow (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : alpha rows = beta rows) (hk : ∀ row ∈ rows, ∀ x, row.seen ≠ .failedAt x) :
    ∃ c q δ : ℝ, alpha rows = c ∧ 0 < q ∧ q < 1 ∧ 0 < δ ∧ ∀ a b, a < b → b - a ≤ δ → c - a = q * (b - a) → IsBest rows a b := by
  obtain ⟨c, c', hc, hc', ⟨p1, hp1, hs1⟩, ⟨p2, hp2, hs2⟩⟩ := real_ages h.le
  obtain rfl : c = c' := EReal.coe_injective (hc.symm.trans (h.trans hc'))
  have A := at_of hl hw h hc
  obtain ⟨δ, hδ, hn⟩ := narrow_near rows c
  -- some range ends at `c` and some begins there
  have f1 : ∃ s, p1.seen = .within s (c : WithTop ℝ) := by
    have hk' := hk p1 hp1
    obtain ⟨seen, t, r, w⟩ := p1
    cases seen with
    | failedAt x => exact (hk' x rfl).elim
    | within s e =>
      induction e with
      | top => exact absurd hs1 (EReal.coe_ne_top _).symm
      | coe e => exact ⟨s, by rw [EReal.coe_injective hs1]⟩
  have f2 : ∃ e, p2.seen = .within (c : WithBot ℝ) e := by
    have hk' := hk p2 hp2
    obtain ⟨seen, t, r, w⟩ := p2
    cases seen with
    | failedAt x => exact (hk' x rfl).elim
    | within s e =>
      induction s with
      | bot => exact absurd hs2 (EReal.coe_ne_bot _).symm
      | coe s => exact ⟨e, by rw [EReal.coe_injective hs2]⟩
  obtain ⟨s1, f1⟩ := f1
  obtain ⟨e2, f2⟩ := f2
  have n1 : ∀ row ∈ rows, 0 ≤ endsAt c row := by
    intro row hrow; unfold endsAt; split
    · exact le_rfl
    · split_ifs
      · exact (hl row hrow).1.le
      · exact le_rfl
  have n2 : ∀ row ∈ rows, 0 ≤ beginsAt c row := by
    intro row hrow; unfold beginsAt; split
    · exact le_rfl
    · split_ifs
      · exact (hl row hrow).1.le
      · exact le_rfl
  have N1 : 0 < (rows.map (endsAt c)).sum := sum_pos_of n1 hp1 (by simp only [endsAt, f1]; simpa using (hl p1 hp1).1)
  have N2 : 0 < (rows.map (beginsAt c)).sum := sum_pos_of n2 hp2 (by simp only [beginsAt, f2]; simpa using (hl p2 hp2).1)
  set q := bestShare rows c with hq
  have q0 : 0 < q := div_pos N1 (by linarith)
  have q1 : q < 1 := (div_lt_one (by linarith)).2 (by linarith)
  have q' : 1 - q = (rows.map (beginsAt c)).sum / ((rows.map (endsAt c)).sum + (rows.map (beginsAt c)).sum) := by
    rw [hq, bestShare]; field_simp; ring
  refine ⟨c, q, δ, hc, q0, q1, hδ, fun a b hab hwd hqa => ⟨hab, fun a' b' hab' => ?_⟩⟩
  have hd : 0 < b - a := sub_pos.2 hab
  have hqd : q * (b - a) < b - a := mul_lt_of_lt_one_left hd q1
  have hqd' : 0 < q * (b - a) := mul_pos q0 hd
  have ha : a < c := by linarith
  have hb : c < b := by linarith
  have hfq : (c - a) / (b - a) = q := by rw [hqa]; field_simp
  have narrow := hn a b (by linarith) (by linarith)
  have here := fun row hrow => (row_at A hk (row := row) hrow hab ha hb).2 (narrow row hrow)
  obtain ⟨L0, L1⟩ := log_lik_share fun row hrow => (here row hrow).1
  have L2 : log (lik rows a b) = (rows.map (endsAt c)).sum * log q + (rows.map (beginsAt c)).sum * log (1 - q) := by
    rw [L1, ← lin_sum]
    congr 1
    exact List.map_congr_left fun row hrow => by rw [(here row hrow).2, hfq]; rfl
  -- any other law
  rcases (lik_nonneg (rows := rows) hab').lt_or_eq with h0 | h0
  swap
  · rw [← h0]; exact L0.le
  have rpos : ∀ row ∈ rows, 0 < row.share a' b' := by
    intro row hrow
    refine (share_nonneg hab' row).lt_of_ne fun h2 => h0.ne' ?_
    exact List.prod_eq_zero (List.mem_map.2 ⟨row, hrow, by rw [← h2, zero_rpow (hl row hrow).1.ne']⟩)
  have ha' : a' < c := by
    have hp := rpos p1 hp1
    obtain ⟨seen, t, r, w⟩ := p1
    obtain rfl : seen = .within s1 (c : WithTop ℝ) := f1
    rw [share_plain_eq A hab' hp1] at hp
    have := len_pos_iff.1 ((div_pos_iff_of_pos_right (sub_pos.2 hab')).1 hp)
    exact (le_lower a' s1).trans_lt (this.trans_le (min_le_right _ _))
  have hb' : c < b' := by
    have hp := rpos p2 hp2
    obtain ⟨seen, t, r, w⟩ := p2
    obtain rfl : seen = .within (c : WithBot ℝ) e2 := f2
    rw [share_plain_eq A hab' hp2] at hp
    have := len_pos_iff.1 ((div_pos_iff_of_pos_right (sub_pos.2 hab')).1 hp)
    exact (le_max_right a' c).trans_lt (this.trans_le (upper_le b' e2))
  have hd' : 0 < b' - a' := sub_pos.2 hab'
  set f := (c - a') / (b' - a') with hf
  have f0 : 0 < f := div_pos (by linarith) hd'
  have f1' : f < 1 := (div_lt_one hd').2 (by linarith)
  rw [← log_le_log_iff h0 L0, L2, (log_lik_share rpos).2]
  have b1 : (rows.map fun row => row.w * log (row.share a' b')).sum ≤ (rows.map (endsAt c)).sum * log f + (rows.map (beginsAt c)).sum * log (1 - f) := by
    rw [← lin_sum]
    exact List.sum_le_sum fun row hrow => (row_at A hk hrow hab' ha' hb').1 (rpos row hrow)
  refine b1.trans ?_
  have t1 := mul_le_mul_of_nonneg_left (log_tangent f0 q0).1 N1.le
  have t2 := mul_le_mul_of_nonneg_left (log_tangent (show 0 < 1 - f by linarith) (show 0 < 1 - q by linarith)).1 N2.le
  have t3 : (rows.map (endsAt c)).sum * ((f - q) / q) + (rows.map (beginsAt c)).sum * ((1 - f - (1 - q)) / (1 - q)) = 0 := by
    have e1 : (rows.map (endsAt c)).sum / q = (rows.map (endsAt c)).sum + (rows.map (beginsAt c)).sum := by rw [hq, bestShare]; field_simp
    have e2 : (rows.map (beginsAt c)).sum / (1 - q) = (rows.map (endsAt c)).sum + (rows.map (beginsAt c)).sum := by rw [q']; field_simp
    calc _ = (rows.map (endsAt c)).sum / q * (f - q) + (rows.map (beginsAt c)).sum / (1 - q) * (q - f) := by ring
      _ = 0 := by rw [e1, e2]; ring
  linarith

/-- **Theorem 3 (b)** of uniform_any.rst, no single one. There are two best answers that differ. -/
theorem one_age_none_single (hl : ∀ row ∈ rows, row.Legal) (hw : NoWindows rows) (h : alpha rows = beta rows) (hk : ∀ row ∈ rows, ∀ x, row.seen ≠ .failedAt x) :
    ∃ a b a' b', IsBest rows a b ∧ IsBest rows a' b' ∧ (a, b) ≠ (a', b') := by
  obtain ⟨c, q, δ, -, q0, -, hδ, key⟩ := one_age_every_narrow hl hw h hk
  have h1 := key (c - q * δ) (c - q * δ + δ) (by linarith) (by linarith) (by ring)
  have h2 := key (c - q * (δ / 2)) (c - q * (δ / 2) + δ / 2) (by linarith) (by linarith) (by ring)
  refine ⟨_, _, _, _, h1, h2, fun he => ?_⟩
  have := (Prod.mk.inj he).1
  have : 0 < q * δ := mul_pos q0 hδ
  linarith

end Surpyval.UniformAnyOneAge

#print axioms Surpyval.UniformAnyOneAge.one_age_no_limit
#print axioms Surpyval.UniformAnyOneAge.one_age_every_narrow
#print axioms Surpyval.UniformAnyOneAge.one_age_none_single
