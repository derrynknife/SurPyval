import SurpyvalProofs.TruncatedLimitsCeiling

/-!
# A member of any family, seen through windows

For the families of truncated.rst that are not of a place and a spread: what its Theorems 3 and 4 and the limit `T` of Theorem 1 need of a family. A `Member` has the chance
to have failed by each time, strictly rising from 0 to 1, and a density. `Gathers` says how members gather at one time.

* `member_no_best_of_one_time` (Theorem 3), `member_touch` (Theorem 4) for any family whose members gather where they have to;
* `members_gather_ceiling`: along members that gather at `c` the log-likelihood ends no higher than `T`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedMembers

open TruncatedDefinitions TruncatedGather TruncatedOneTime TruncatedTouch TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedEnough

/-- One law, by the chance to have failed by a time and its density. -/
structure Member where
  upTo : EReal → ℝ
  dens : ℝ → ℝ
  bot : upTo ⊥ = 0
  top : upTo ⊤ = 1
  mono : StrictMono upTo
  dens_pos : ∀ y, 0 < dens y

namespace Member

variable (M : Member)

lemma nonneg (e : EReal) : 0 ≤ M.upTo e := M.bot ▸ M.mono.monotone bot_le
lemma le_one (e : EReal) : M.upTo e ≤ 1 := M.top ▸ M.mono.monotone le_top
lemma pos (y : ℝ) : 0 < M.upTo y := M.bot ▸ M.mono (EReal.bot_lt_coe y)
lemma lt_one (y : ℝ) : M.upTo y < 1 := M.top ▸ M.mono (EReal.coe_lt_top y)

/-- The chance of a range. -/
def chance (p q : EReal) : ℝ := M.upTo q - M.upTo p

lemma chance_pos {p q : EReal} (h : p < q) : 0 < M.chance p q := sub_pos.mpr (M.mono h)

lemma chance_le_one (p q : EReal) : M.chance p q ≤ 1 := by have := M.nonneg p; have := M.le_one q; unfold chance; linarith

lemma chance_mono {p q l r : EReal} (h1 : l ≤ p) (h2 : q ≤ r) : M.chance p q ≤ M.chance l r := by
  have := M.mono.monotone h1; have := M.mono.monotone h2; unfold chance; linarith

noncomputable def seen : LineSeen → ℝ
  | .at y => M.dens y
  | .within p q => M.chance p q

/-- What a row adds to the log-likelihood. -/
noncomputable def add (row : LineRow) : ℝ := row.n * (log (M.seen row.seen) - log (M.chance row.l row.r))

noncomputable def lik {ι : Type*} [Fintype ι] (D : ι → LineRow) : ℝ := ∑ i, M.add (D i)

end Member

/-- The members of a law of a place and a spread. -/
noncomputable def ofLaw (L : Law) {a : ℝ} (ha : 0 < a) (b : ℝ) : Member := ⟨L.upTo a b, L.dens a b, rfl, rfl, L.upTo_strictMono ha b, L.dens_pos ha b⟩

variable {ι : Type*} [Fintype ι] {D : ι → LineRow} {c : ℝ} {lw rw : EReal}

/-! ## Without a limit -/

/-- A range that says something adds less than `0`. -/
lemma member_range_neg (M : Member) {p q l r : EReal} {n : ℝ} (hn : 0 < n) (h1 : l ≤ p) (h2 : p < q) (h3 : q ≤ r)
    (h : l < p ∨ q < r) : M.add ⟨.within p q, l, r, n⟩ < 0 := by
  have m := M.mono
  have hlt : M.chance p q < M.chance l r := by
    unfold Member.chance
    rcases h with h | h
    · have := m h; have := m.monotone h3; linarith
    · have := m h; have := m.monotone h1; linarith
  exact mul_neg_of_pos_of_neg hn (sub_neg.mpr (log_lt_log (M.chance_pos h2) hlt))

lemma member_neg (hD : Data D) (h0 : ¬ SomeKnown D) (M : Member) : M.lik D < 0 := by
  have h : ∀ i, M.add (D i) < 0 := fun i => by
    have hl := hD.legal i; have hs := hD.speaks i
    have h0 : ∀ y, (D i).seen ≠ .at y := fun y e => h0 ⟨i, y, e⟩
    revert hl hs h0
    generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    intro hl hs h0
    cases seen with
    | «at» y => exact absurd rfl (h0 y)
    | within p q => exact member_range_neg M hl.1 hl.2.1 hl.2.2.1 hl.2.2.2 hs
  haveI := hD.nonempty
  exact Finset.sum_neg (fun i _ => h i) Finset.univ_nonempty

/-- The share of `(lw, c]` in `(lw, rw]`. -/
noncomputable def shareOf (M : Member) (c : ℝ) (lw rw : EReal) : ℝ := M.chance lw c / M.chance lw rw

lemma shareOf_mem (h1 : lw < c) (h2 : (c : EReal) < rw) (M : Member) : 0 < shareOf M c lw rw ∧ shareOf M c lw rw < 1 := by
  have p := M.chance_pos h1
  have q := M.chance_pos (h1.trans h2)
  refine ⟨div_pos p q, (div_lt_one q).mpr ?_⟩
  have := M.mono h2
  unfold Member.chance; linarith

lemma one_sub_shareOf (h1 : lw < c) (h2 : (c : EReal) < rw) (M : Member) :
    1 - shareOf M c lw rw = M.chance c rw / M.chance lw rw := by
  have q := (M.chance_pos (h1.trans h2)).ne'
  unfold shareOf; field_simp; unfold Member.chance; ring

variable {M : Member}

lemma member_le_ceiling (hT : Touch D c lw rw) (M : Member) (i : ι) :
    M.add (D i) ≤ ceiling c (shareOf M c lw rw) (D i) ∧
      (¬ Fills c lw rw (D i) → M.add (D i) < ceiling c (shareOf M c lw rw) (D i)) := by
  classical
  have hl := hT.data.legal i; have hs := hT.data.speaks i
  have hE := hT.ends i; have hS := hT.starts i
  have hb : (D i).EndsAt c → (D i).StartsAt c → False := fun h1 h2 => not_both hl h1 h2 fun y e => hT.known ⟨i, y, e⟩
  have h0 : ∀ y, (D i).seen ≠ .at y := fun y e => hT.known ⟨i, y, e⟩
  have hw0 := shareOf_mem hT.before hT.after M
  have e1 := one_sub_shareOf hT.before hT.after M
  have m := M.mono
  revert hl hs hE hS hb h0
  generalize D i = row
  obtain ⟨seen, l, r, n⟩ := row
  intro hl hs hE hS hb h0
  cases seen with
  | «at» y => exact absurd rfl (h0 y)
  | within p q =>
    obtain ⟨hn, h1, h2, h3⟩ := hl
    have pw := M.chance_pos ((h1.trans_lt h2).trans_le h3)
    have ps := M.chance_pos h2
    have eadd : M.add ⟨.within p q, l, r, n⟩ = n * log (M.chance p q / M.chance l r) := by
      rw [log_div ps.ne' pw.ne']; rfl
    have hn : 0 < n := hn
    by_cases c1 : LineRow.EndsAt c ⟨.within p q, l, r, n⟩
    · have c2 : ¬ LineRow.StartsAt c ⟨.within p q, l, r, n⟩ := fun h => hb c1 h
      obtain ⟨k1, k2⟩ := hE c1
      obtain ⟨rfl, hr⟩ := id c1
      simp only [LineRow.stops] at hr h2 h3 c1 c2 hb hS hE eadd ps ⊢
      have g1 : M.chance p c / M.chance l r ≤ M.chance l c / M.chance l r := by
        have := M.chance_mono h1 (le_refl (c : EReal)); gcongr
      have g2 := TruncatedTouch.share_rises (m.monotone k1) (m (h1.trans_lt h2)) (m hT.after) (m.monotone k2)
      have hc : ceiling c (shareOf M c lw rw) ⟨.within p c, l, r, n⟩ = n * log (shareOf M c lw rw) := by
        simp [ceiling, c1, c2]
      rw [hc, eadd]
      refine ⟨?_, fun hf => ?_⟩
      · exact mul_le_mul_of_nonneg_left (log_le_log (div_pos ps pw) (g1.trans g2.1)) hn.le
      · refine mul_lt_mul_of_pos_left (log_lt_log (div_pos ps pw) ?_) hn
        by_cases c3 : l < p
        · refine lt_of_lt_of_le ?_ g2.1
          have : M.chance p c < M.chance l c := by have := m c3; unfold Member.chance; linarith
          change _ < M.chance l c / M.chance l r
          gcongr
        · obtain rfl : l = p := le_antisymm h1 (not_lt.mp c3)
          refine g2.2 ?_
          by_contra hcon
          push Not at hcon
          refine hf ⟨?_, ?_, Or.inl ?_⟩
          · exact le_antisymm (m.le_iff_le.mp hcon.1) k1
          · exact le_antisymm (m.le_iff_le.mp hcon.2) k2
          · have : l = lw := le_antisymm (m.le_iff_le.mp hcon.1) k1
            simp [this]
    · by_cases c2 : LineRow.StartsAt c ⟨.within p q, l, r, n⟩
      · obtain ⟨k1, k2⟩ := hS c2
        obtain ⟨rfl, hl'⟩ := id c2
        simp only [LineRow.starts] at hl' h1 h2 c1 c2 hb hS hE eadd ps ⊢
        have g1 : M.chance c q / M.chance l r ≤ M.chance c r / M.chance l r := by
          have := M.chance_mono (le_refl (c : EReal)) h3; gcongr
        have g2 := TruncatedTouch.share_rises (neg_le_neg (m.monotone k2)) (neg_lt_neg (m (h2.trans_le h3))) (neg_lt_neg (m hT.before)) (neg_le_neg (m.monotone k1))
        have f1 : M.chance c r / M.chance l r = (-M.upTo c - -M.upTo r) / (-M.upTo l - -M.upTo r) := by
          unfold Member.chance; congr 1 <;> ring
        have f2 : 1 - shareOf M c lw rw = (-M.upTo c - -M.upTo rw) / (-M.upTo lw - -M.upTo rw) := by
          rw [e1]; unfold Member.chance; congr 1 <;> ring
        rw [← f1, ← f2] at g2
        have hc : ceiling c (shareOf M c lw rw) ⟨.within c q, l, r, n⟩ = n * log (1 - shareOf M c lw rw) := by
          simp [ceiling, c1, c2]
        rw [hc, eadd]
        refine ⟨?_, fun hf => ?_⟩
        · exact mul_le_mul_of_nonneg_left (log_le_log (div_pos ps pw) (g1.trans g2.1)) hn.le
        · refine mul_lt_mul_of_pos_left (log_lt_log (div_pos ps pw) ?_) hn
          by_cases c3 : q < r
          · refine lt_of_lt_of_le ?_ g2.1
            have : M.chance c q < M.chance c r := by have := m c3; unfold Member.chance; linarith
            gcongr
          · obtain rfl : q = r := le_antisymm h3 (not_lt.mp c3)
            refine g2.2 ?_
            by_contra hcon
            push Not at hcon
            have e2 : q = rw := le_antisymm k2 (m.le_iff_le.mp (neg_le_neg_iff.mp hcon.1))
            have e3 : l = lw := le_antisymm k1 (m.le_iff_le.mp (neg_le_neg_iff.mp hcon.2))
            exact hf ⟨e3, e2, Or.inr (by simp [e2])⟩
      · have hneg : M.add ⟨.within p q, l, r, n⟩ < 0 := member_range_neg M hn h1 h2 h3 hs
        have hc : ceiling c (shareOf M c lw rw) ⟨.within p q, l, r, n⟩ = 0 := by simp [ceiling, c1, c2]
        rw [hc]; exact ⟨hneg.le, fun _ => hneg⟩

/-- **Theorem 4: no member is above `T`.** For every law. -/
theorem member_touch_le (hT : Touch D c lw rw) (M : Member) : M.lik D ≤ split (endWeight D c) (startWeight D c) := by
  have hw := shareOf_mem hT.before hT.after M
  obtain ⟨hu, hv⟩ := weights_pos hT
  calc M.lik D ≤ ∑ i, ceiling c (shareOf M c lw rw) (D i) := Finset.sum_le_sum fun i _ => (member_le_ceiling hT M i).1
    _ = _ := sum_ceiling _
    _ ≤ _ := (split_best hu hv hw.1 hw.2).1

/-- With a row that fills no side of the window every member is below `T`. -/
lemma member_touch_lt (hT : Touch D c lw rw) (hf : ¬ ∀ i, Fills c lw rw (D i)) (M : Member) :
    M.lik D < split (endWeight D c) (startWeight D c) := by
  push Not at hf
  obtain ⟨i, hi⟩ := hf
  have hw := shareOf_mem hT.before hT.after M
  obtain ⟨hu, hv⟩ := weights_pos hT
  calc M.lik D < ∑ i, ceiling c (shareOf M c lw rw) (D i) :=
        Finset.sum_lt_sum (fun i _ => (member_le_ceiling hT M i).1) ⟨i, Finset.mem_univ i, (member_le_ceiling hT M i).2 hi⟩
    _ = _ := sum_ceiling _
    _ ≤ _ := (split_best hu hv hw.1 hw.2).1

/-- With every row a side of the window the log-likelihood goes by the share alone. -/
lemma member_of_fills (hT : Touch D c lw rw) (hf : ∀ i, Fills c lw rw (D i)) (M : Member) :
    M.lik D = endWeight D c * log (shareOf M c lw rw) + startWeight D c * log (1 - shareOf M c lw rw) := by
  classical
  rw [← sum_ceiling]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := hf i
  revert h
  generalize D i = row
  obtain ⟨seen, l, r, n⟩ := row
  rintro ⟨rfl, rfl, h⟩
  have q := M.chance_pos (hT.before.trans hT.after)
  simp only at h
  rcases h with rfl | rfl
  · have c1 : LineRow.EndsAt c ⟨.within l c, l, r, n⟩ := ⟨rfl, hT.after⟩
    have c2 : ¬ LineRow.StartsAt c ⟨.within l c, l, r, n⟩ := fun h => absurd h.2 (by rw [← h.1]; exact lt_irrefl _)
    simp only [ceiling, c1, c2, ite_true, ite_false, zero_mul, add_zero, shareOf]
    rw [log_div (M.chance_pos hT.before).ne' q.ne']; rfl
  · have c1 : ¬ LineRow.EndsAt c ⟨.within c r, l, r, n⟩ := fun h => absurd h.2 (by rw [← h.1]; exact lt_irrefl _)
    have c2 : LineRow.StartsAt c ⟨.within c r, l, r, n⟩ := ⟨rfl, hT.before⟩
    simp only [ceiling, c1, c2, ite_true, ite_false, zero_mul, zero_add]
    rw [one_sub_shareOf hT.before hT.after M, log_div (M.chance_pos hT.after).ne' q.ne']; rfl


/-! ## Members that gather at one time -/

/-- The members gather at `t`, with the share `z` of the failures before it in the end. -/
structure Gathers {α : Type*} (u : Filter α) (M : α → Member) (t z : ℝ) : Prop where
  share : 0 < z ∧ z < 1
  here : Tendsto (fun k => (M k).upTo t) u (𝓝 z)
  before : ∀ x : EReal, ∀ y : ℝ, x < y → y ≤ t → Tendsto (fun k => (M k).upTo x / (M k).upTo y) u (𝓝 0)
  after : ∀ x : ℝ, ∀ y : EReal, t ≤ x → (x : EReal) < y → Tendsto (fun k => (1 - (M k).upTo y) / (1 - (M k).upTo x)) u (𝓝 0)

/-- So steeply that a failure at a known time gains without end. -/
def Steeply {α : Type*} (u : Filter α) (M : α → Member) (t : ℝ) : Prop := ∀ y ≤ t, Tendsto (fun k => (M k).dens y / (M k).upTo y) u atTop

section
variable {α : Type*} {u : Filter α} {M : α → Member} {t z : ℝ}

lemma Gathers.low (h : Gathers u M t z) {x : EReal} (hx : x < t) : Tendsto (fun k => (M k).upTo x) u (𝓝 0) := by
  have := (h.before x t hx le_rfl).mul h.here
  rw [zero_mul] at this
  exact this.congr fun k => div_mul_cancel₀ _ ((M k).pos t).ne'

lemma Gathers.high (h : Gathers u M t z) {x : EReal} (hx : (t : EReal) < x) : Tendsto (fun k => (M k).upTo x) u (𝓝 1) := by
  have := ((h.after t x le_rfl hx).mul (h.here.const_sub 1)).const_sub 1
  rw [zero_mul, sub_zero] at this
  exact this.congr fun k => by rw [div_mul_cancel₀ _ (sub_pos.mpr ((M k).lt_one t)).ne']; ring

lemma Gathers.outside_low (h : Gathers u M t z) {l p r : EReal} (h1 : l < p) (h2 : p < t) (h3 : p < r) :
    Tendsto (fun k => (M k).chance l p / (M k).chance l r) u (𝓝 0) := by
  obtain ⟨m, hm, hmt, hmr⟩ : ∃ m : ℝ, p < m ∧ m ≤ t ∧ (m : EReal) ≤ r := by
    rcases le_total (t : EReal) r with h | h
    · exact ⟨t, h2, le_rfl, h⟩
    · induction r with
      | bot => exact absurd h3 not_lt_bot
      | top => exact absurd h (by simp)
      | coe r => exact ⟨r, h3, EReal.coe_le_coe_iff.mp h, le_rfl⟩
  refine squeeze_zero (fun k => div_nonneg ((M k).chance_pos h1).le ((M k).chance_pos (h1.trans h3)).le) (fun k => ?_) (h.before p m hm hmt)
  have h5 := (M k).mono.monotone hmr
  have h6 := (M k).pos m
  calc (M k).chance l p / (M k).chance l r ≤ (M k).upTo p / (M k).upTo r := sub_div_sub_le ((M k).nonneg _) ((M k).mono h3).le ((M k).mono (h1.trans h3))
    _ ≤ _ := by have := (M k).nonneg p; gcongr

lemma Gathers.outside_high (h : Gathers u M t z) {l q r : EReal} (h1 : l < q) (h2 : (t : EReal) < q) (h3 : q < r) :
    Tendsto (fun k => (M k).chance q r / (M k).chance l r) u (𝓝 0) := by
  obtain ⟨m, hm, hmt, hml⟩ : ∃ m : ℝ, (m : EReal) < q ∧ t ≤ m ∧ l ≤ m := by
    rcases le_total l (t : EReal) with h | h
    · exact ⟨t, h2, le_rfl, h⟩
    · induction l with
      | bot => exact absurd h (by simp)
      | top => exact absurd h1 not_top_lt
      | coe l => exact ⟨l, h1, EReal.coe_le_coe_iff.mp h, le_rfl⟩
  refine squeeze_zero (fun k => div_nonneg ((M k).chance_pos h3).le ((M k).chance_pos (h1.trans h3)).le) (fun k => ?_) (h.after m q hmt hm)
  have h5 := (M k).mono.monotone hml
  have h6 := (M k).lt_one m
  have h7 := (M k).le_one r
  have h8 := (M k).le_one q
  have h9 := (M k).mono h1
  have h10 := (M k).mono h3
  have e : ∀ x y : EReal, (M k).chance x y = (1 - (M k).upTo x) - (1 - (M k).upTo y) := fun x y => by unfold Member.chance; ring
  rw [e, e]
  calc _ ≤ (1 - (M k).upTo q) / (1 - (M k).upTo l) := sub_div_sub_le (by linarith) (by linarith) (by linarith)
    _ ≤ _ := by gcongr

/-- What a range that `t` explains tends to. -/
lemma Gathers.range (h : Gathers u M t z) {row : LineRow} (hl : row.Legal) (hk : ∀ y, row.seen ≠ .at y) (hs : row.l < row.starts → row.starts ≤ t) (he : row.stops < row.r → (t : EReal) ≤ row.stops) :
    Tendsto (fun k => (M k).add row) u (𝓝 (ceiling t z row)) := by
  classical
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd rfl (hk y)
  | within p q =>
    obtain ⟨-, h1, h2, h3⟩ := hl
    simp only [LineRow.starts, LineRow.stops] at hs he
    have e1 : LineRow.EndsAt t ⟨.within p q, l, r, n⟩ ↔ q = t ∧ q < r :=
      ⟨fun h => ⟨h.1, by have := h.1; simp only [LineRow.stops] at this; rw [this]; exact h.2⟩, fun h => ⟨h.1, h.1 ▸ h.2⟩⟩
    have e2 : LineRow.StartsAt t ⟨.within p q, l, r, n⟩ ↔ p = t ∧ l < p :=
      ⟨fun h => ⟨h.1, by have := h.1; simp only [LineRow.starts] at this; rw [this]; exact h.2⟩, fun h => ⟨h.1, h.1 ▸ h.2⟩⟩
    have fin : ∀ {s : ℝ}, 0 < s → Tendsto (fun k => (M k).chance p q / (M k).chance l r) u (𝓝 s) → Tendsto (fun k => (M k).add ⟨.within p q, l, r, n⟩) u (𝓝 (n * log s)) := fun hs0 h => by
      refine ((h.log hs0.ne').const_mul n).congr fun k => ?_
      rw [log_div ((M k).chance_pos h2).ne' ((M k).chance_pos ((h1.trans_lt h2).trans_le h3)).ne']; rfl
    unfold ceiling
    simp only [e1, e2]
    by_cases k1 : q = t ∧ q < r
    · have k2 : ¬ (p = t ∧ l < p) := fun h => absurd h2 (by rw [k1.1, h.1]; exact lt_irrefl _)
      simp only [if_pos k1, if_neg k2, zero_mul, add_zero]
      obtain ⟨rfl, hr⟩ := k1
      have w : Tendsto (fun k => (M k).chance l r) u (𝓝 (1 - 0)) := (h.high hr).sub (h.low (h1.trans_lt h2))
      have v : Tendsto (fun k => (M k).chance p t) u (𝓝 (z - 0)) := h.here.sub (h.low h2)
      exact fin h.share.1 (by simpa [Pi.div_def] using v.div w (by norm_num))
    · by_cases k2 : p = t ∧ l < p
      · simp only [if_neg k1, if_pos k2, zero_mul, zero_add]
        obtain ⟨rfl, hl⟩ := k2
        have w : Tendsto (fun k => (M k).chance l r) u (𝓝 (1 - 0)) := (h.high (h2.trans_le h3)).sub (h.low hl)
        have v : Tendsto (fun k => (M k).chance t q) u (𝓝 (1 - z)) := (h.high h2).sub h.here
        exact fin (sub_pos.mpr h.share.2) (by simpa [Pi.div_def] using v.div w (by norm_num))
      · simp only [if_neg k1, if_neg k2, zero_mul, add_zero]
        have hb : Tendsto (fun k => (M k).chance l p / (M k).chance l r) u (𝓝 0) := by
          rcases (show l ≤ p from h1).eq_or_lt with e | hl
          · simpa [Member.chance, e] using tendsto_const_nhds
          · exact h.outside_low hl (lt_of_le_of_ne (hs hl) fun e => k2 ⟨e, hl⟩) (h2.trans_le h3)
        have ha : Tendsto (fun k => (M k).chance q r / (M k).chance l r) u (𝓝 0) := by
          rcases (show q ≤ r from h3).eq_or_lt with e | hr
          · simpa [Member.chance, e] using tendsto_const_nhds
          · exact h.outside_high (h1.trans_lt h2) (lt_of_le_of_ne (he hr) fun e => k1 ⟨e.symm, hr⟩) hr
        have := (tendsto_const_nhds (x := (1 : ℝ)) (f := u)).sub (hb.add ha)
        simp only [add_zero, sub_zero] at this
        have := fin one_pos (this.congr fun k => by
          have hw := ((M k).chance_pos ((h1.trans_lt h2).trans_le h3)).ne'
          field_simp; unfold Member.chance; ring)
        simpa using this

/-- A failure at a known time that `t` explains gains without end. -/
lemma Gathers.known (h : Gathers u M t z) (hs : Steeply u M t) {row : LineRow} (hl : row.Legal) {y : ℝ} (e : row.seen = .at y) (h1 : row.l < row.starts → row.starts ≤ t)
    (h2 : row.stops < row.r → (t : EReal) ≤ row.stops) : Tendsto (fun k => (M k).add row) u atTop := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : seen = .at y := e
  obtain ⟨n0, g1, g2⟩ := hl
  have hy : y ≤ t := EReal.coe_le_coe_iff.mp (h1 g1)
  have pw := fun k => (M k).chance_pos (g1.trans_le g2)
  -- the density over the chance of the window
  have grow : Tendsto (fun k => (M k).dens y / (M k).chance l r) u atTop := by
    rcases (show (y : EReal) ≤ r from g2).eq_or_lt with rfl | hr
    · refine tendsto_atTop_mono (fun k => ?_) (hs y hy)
      refine div_le_div_of_nonneg_left ((M k).dens_pos y).le (pw k) ?_
      have := (M k).nonneg l; unfold Member.chance; linarith
    · obtain rfl : y = t := le_antisymm hy (EReal.coe_le_coe_iff.mp (h2 hr))
      refine tendsto_atTop_mono (fun k => ?_) ((hs y le_rfl).atTop_mul_pos h.share.1 h.here)
      rw [div_mul_cancel₀ _ ((M k).pos y).ne', le_div_iff₀ (pw k)]
      exact mul_le_of_le_one_right ((M k).dens_pos y).le ((M k).chance_le_one _ _)
  refine ((tendsto_log_atTop.comp grow).const_mul_atTop n0).congr fun k => ?_
  simp only [Function.comp_apply]
  rw [log_div ((M k).dens_pos y).ne' (pw k).ne']; rfl

/-- What a row that `t` explains does. -/
lemma Gathers.lik_tends (h : Gathers u M t z) (hD : Data D) (h0 : ¬ SomeKnown D) (hx : Explains D t) :
    Tendsto (fun k => (M k).lik D) u (𝓝 (endWeight D t * log z + startWeight D t * log (1 - z))) := by
  rw [← sum_ceiling]
  exact tendsto_finsetSum _ fun i _ => h.range (hD.legal i) (fun y e => h0 ⟨i, y, e⟩) (explains_iff.mp hx i).1 (explains_iff.mp hx i).2

/-- With a failure at a known time the log-likelihood has no upper limit along them. -/
lemma Gathers.lik_atTop (h : Gathers u M t z) (hs : Steeply u M t) (hD : Data D) (hk : SomeKnown D) (hx : Explains D t) : Tendsto (fun k => (M k).lik D) u atTop := by
  classical
  obtain ⟨j, y, e⟩ := hk
  have low : ∀ i, ∃ m : ℝ, ∀ᶠ k in u, m ≤ (M k).add (D i) := fun i => by
    by_cases hk : ∃ y, (D i).seen = .at y
    · obtain ⟨y, e⟩ := hk
      exact ⟨0, (h.known hs (hD.legal i) e (explains_iff.mp hx i).1 (explains_iff.mp hx i).2).eventually_ge_atTop 0⟩
    · exact ⟨_, (h.range (hD.legal i) (not_exists.mp hk) (explains_iff.mp hx i).1 (explains_iff.mp hx i).2).eventually (eventually_ge_nhds (sub_one_lt _))⟩
  choose m hm using low
  have hj := h.known hs (hD.legal j) e (explains_iff.mp hx j).1 (explains_iff.mp hx j).2
  refine tendsto_atTop_mono' u ?_ (tendsto_atTop_add_const_right u (∑ i ∈ Finset.univ.erase j, m i) hj)
  filter_upwards [eventually_all.mpr hm] with k hk
  have := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ.erase j) => hk i
  unfold Member.lik
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)]; linarith

end

/-! ## Theorems 3 and 4 for a family -/

/-- Some members of the family gather at `t`, with any share before it, as steeply as is asked. -/
def Gatherer {Θ : Type*} (M : Θ → Member) (t : ℝ) : Prop := ∀ z, 0 < z → z < 1 → ∃ θ : ℕ → Θ, Gathers atTop (fun k => M (θ k)) t z ∧ Steeply atTop (fun k => M (θ k)) t

variable {Θ : Type*} {F : Θ → Member}

/-- **Theorem 3 for any family**: where one time explains every row, and `s* < e*` or some row is a failure at a known time, there is no highest point. With such a failure the log-likelihood has no upper
limit, and without one it comes near 0 and never gets there. -/
theorem member_no_best_of_one_time (hD : Data D) {t : ℝ} (hx : Explains D t) (hG : Gatherer F t) (h : (lastStart D < t ∧ (t : EReal) < firstEnd D) ∨ SomeKnown D) :
    (¬ ∃ θ, ∀ θ', (F θ').lik D ≤ (F θ).lik D) ∧ (SomeKnown D → ∀ B, ∃ θ, B < (F θ).lik D) ∧ (¬ SomeKnown D → (∀ θ, (F θ).lik D < 0) ∧ ∀ e > 0, ∃ θ, -e < (F θ).lik D) := by
  classical
  obtain ⟨θ, h1, h2⟩ := hG (1 / 2) (by norm_num) (by norm_num)
  have known : SomeKnown D → ∀ B, ∃ θ, B < (F θ).lik D := fun hk B => by
    obtain ⟨k, hk⟩ := ((h1.lik_atTop h2 hD hk hx).eventually_gt_atTop B).exists
    exact ⟨_, hk⟩
  have neg : ¬ SomeKnown D → (∀ θ, (F θ).lik D < 0) ∧ ∀ e > 0, ∃ θ, -e < (F θ).lik D := fun hk => by
    refine ⟨fun θ => member_neg hD hk _, fun e he => ?_⟩
    obtain ⟨k1, k2⟩ := h.resolve_right hk
    have w1 : endWeight D t = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right fun c => by
      have := k2.trans_le (iInf_le (fun i => insideEnd (D i)) i)
      rw [insideEnd, if_pos (by rw [c.1]; exact c.2), c.1] at this; exact lt_irrefl _ this
    have w2 : startWeight D t = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right fun c => by
      have := (le_iSup (fun i => insideStart (D i)) i).trans_lt k1
      rw [insideStart, if_pos (by rw [c.1]; exact c.2), c.1] at this; exact lt_irrefl _ this
    have := h1.lik_tends hD hk hx
    rw [w1, w2, zero_mul, zero_mul, add_zero] at this
    obtain ⟨k, hk⟩ := (this.eventually (lt_mem_nhds (show -e < 0 by linarith))).exists
    exact ⟨_, hk⟩
  refine ⟨?_, known, neg⟩
  rintro ⟨θ', hb⟩
  by_cases hk : SomeKnown D
  · obtain ⟨θ, hθ⟩ := known hk ((F θ').lik D)
    exact absurd (hb θ) (not_le.mpr hθ)
  · obtain ⟨n1, n2⟩ := neg hk
    obtain ⟨θ, hθ⟩ := n2 (-(F θ').lik D) (by linarith [n1 θ'])
    exact absurd (hb θ) (not_le.mpr (by linarith))

/-- `T` is come near to, by members that gather. -/
lemma member_touch_near (hD : Data D) (hc : Touched D c) (hG : Gatherer F c) :
    ∃ θ : ℕ → Θ, ∃ z, Gathers atTop (fun k => F (θ k)) c z ∧ Tendsto (fun k => (F (θ k)).lik D) atTop (𝓝 (split (endWeight D c) (startWeight D c))) := by
  obtain ⟨w1, w2⟩ := both_weights_pos hD hc.1 hc.2.1
  obtain ⟨θ, h1, -⟩ := hG (endWeight D c / (endWeight D c + startWeight D c)) (by positivity) ((div_lt_one (by positivity)).mpr (by linarith))
  refine ⟨θ, _, h1, ?_⟩
  have := h1.lik_tends hD hc.2.2 ⟨hc.1.le, hc.2.1.ge⟩
  have e : 1 - endWeight D c / (endWeight D c + startWeight D c) = startWeight D c / (endWeight D c + startWeight D c) := by
    have : endWeight D c + startWeight D c ≠ 0 := by positivity
    field_simp; ring
  rwa [e] at this

/-- **Theorem 4 for any family**: no member is above `T`; and with every row a side of the one window the members that give the sides the shares of the weights are the highest points, and else there is none. -/
theorem member_touch (hT : Touch D c lw rw) (hG : Gatherer F c) : (∀ θ, (F θ).lik D ≤ split (endWeight D c) (startWeight D c)) ∧
    ((¬ ∀ i, Fills c lw rw (D i)) → ¬ ∃ θ, ∀ θ', (F θ').lik D ≤ (F θ).lik D) ∧
    ((∀ i, Fills c lw rw (D i)) → ∀ θ, (∀ θ', (F θ').lik D ≤ (F θ).lik D) ↔ shareOf (F θ) c lw rw = endWeight D c / (endWeight D c + startWeight D c)) := by
  obtain ⟨hu, hv⟩ := weights_pos hT
  obtain ⟨θ, z, -, hlim⟩ := member_touch_near (F := F) hT.data ⟨hT.start, hT.stop, hT.known⟩ hG
  refine ⟨fun θ => member_touch_le hT _, fun hf => ?_, fun hf θ' => ?_⟩
  · rintro ⟨θ', hb⟩
    obtain ⟨k, hk⟩ := (hlim.eventually (lt_mem_nhds (member_touch_lt hT hf (F θ')))).exists
    exact absurd (hb (θ k)) (not_le.mpr hk)
  · have hw := shareOf_mem hT.before hT.after (F θ')
    have e1 : 1 - endWeight D c / (endWeight D c + startWeight D c) = startWeight D c / (endWeight D c + startWeight D c) := by
      have : endWeight D c + startWeight D c ≠ 0 := by positivity
      field_simp; ring
    constructor
    · intro hb
      by_contra hne
      have h3 := (split_best hu hv hw.1 hw.2).2 hne
      rw [← member_of_fills hT hf (F θ')] at h3
      obtain ⟨k, hk⟩ := (hlim.eventually (lt_mem_nhds h3)).exists
      exact absurd (hb (θ k)) (not_le.mpr hk)
    · intro h θ''
      refine (member_touch_le hT (F θ'')).trans (le_of_eq ?_)
      rw [member_of_fills hT hf (F θ'), h, e1]; rfl

/-! ## Nothing ends higher -/

/-- **Along members that gather at `c`** the log-likelihood ends no higher than `T`. That is asked for less here than in `Gathers`: only that all chance before and after `c` runs off. -/
theorem members_gather_ceiling {α : Type*} {u : Filter α} [u.NeBot] {M : α → Member} (hD : Data D) (hc : Touched D c) (h1 : ∀ x < c, Tendsto (fun k => (M k).upTo (x : ℝ)) u (𝓝 0))
    (h2 : ∀ x > c, Tendsto (fun k => (M k).upTo (x : ℝ)) u (𝓝 1)) {B : ℝ} (hM : ∀ᶠ k in u, B ≤ (M k).lik D) : B ≤ split (endWeight D c) (startWeight D c) := by
  classical
  have before : ∀ e : EReal, e < c → Tendsto (fun k => (M k).upTo e) u (𝓝 0) := fun e he => by
    induction e with
    | bot => simpa [Member.bot] using tendsto_const_nhds
    | top => exact absurd he not_top_lt
    | coe x => exact h1 x (EReal.coe_lt_coe_iff.mp he)
  have after : ∀ e : EReal, (c : EReal) < e → Tendsto (fun k => (M k).upTo e) u (𝓝 1) := fun e he => by
    induction e with
    | bot => exact absurd he not_lt_bot
    | top => simpa [Member.top] using tendsto_const_nhds
    | coe x => exact h2 x (EReal.coe_lt_coe_iff.mp he)
  have key : ∀ i, Under u (fun k => (M k).add (D i) - ceiling c ((M k).upTo c) (D i)) 0 := fun i => by
    have hl := hD.legal i
    have hk : ∀ y, (D i).seen ≠ .at y := fun y e => hc.2.2 ⟨i, y, e⟩
    have hn : (D i).EndsAt c → (D i).StartsAt c → False := fun h1 h2 => not_both hl h1 h2 hk
    have hs := hD.speaks i
    unfold ceiling
    revert hl hk hn hs
    obtain ⟨seen, l, r, n⟩ := D i
    intro hl hk hn hs
    cases seen with
    | «at» y => exact absurd rfl (hk y)
    | within p q =>
      obtain ⟨n0, g1, g2, g3⟩ := hl
      have win : l < c → (c : EReal) < r → Tendsto (fun k => -(n * log ((M k).chance l r))) u (𝓝 0) := fun k1 k2 => by
        have := (((after r k2).sub (before l k1)).log (by norm_num)).const_mul n |>.neg
        simpa [Member.chance] using this
      by_cases c1 : (LineRow.mk (.within p q) l r n).EndsAt c
      · obtain ⟨e, hr⟩ := id c1
        obtain rfl : q = c := e
        simp only [if_pos c1, if_neg (hn c1), zero_mul, add_zero]
        refine fun e he => ((win (g1.trans_lt g2) hr).under e he).mono fun k hw => ?_
        refine le_trans ?_ hw
        have k1 : (M k).chance p c ≤ (M k).upTo c := by have := (M k).nonneg p; unfold Member.chance; linarith
        have := mul_le_mul_of_nonneg_left (log_le_log ((M k).chance_pos g2) k1) n0.le
        simp only [Member.add, Member.seen]; linarith
      · by_cases c2 : (LineRow.mk (.within p q) l r n).StartsAt c
        · obtain ⟨e, hr⟩ := id c2
          obtain rfl : p = c := e
          simp only [if_pos c2, if_neg c1, zero_mul, zero_add]
          refine fun e he => ((win hr (g2.trans_le g3)).under e he).mono fun k hw => ?_
          refine le_trans ?_ hw
          have k1 : (M k).chance c q ≤ 1 - (M k).upTo c := by have := (M k).le_one q; unfold Member.chance; linarith
          have := mul_le_mul_of_nonneg_left (log_le_log ((M k).chance_pos g2) k1) n0.le
          simp only [Member.add, Member.seen]; linarith
        · simp only [if_neg c1, if_neg c2, zero_mul, add_zero]
          refine under_le (.of_forall fun k => ?_)
          rw [sub_zero]; exact (member_range_neg (M k) n0 g1 g2 g3 hs).le
  have hw : 0 ≤ endWeight D c ∧ 0 ≤ startWeight D c := by
    constructor <;> exact Finset.sum_nonneg fun i _ => by split_ifs; exacts [(hD.legal i).1.le, le_rfl]
  have := sum_under (M := B - split (endWeight D c) (startWeight D c)) key (hM.mono fun k hk => by
    rw [Finset.sum_sub_distrib, sum_ceiling]
    have := split_best_zero hw.1 hw.2 ((M k).pos c) ((M k).lt_one c)
    unfold Member.lik at hk; linarith)
  rw [Finset.sum_const_zero] at this
  linarith

end Surpyval.TruncatedMembers
