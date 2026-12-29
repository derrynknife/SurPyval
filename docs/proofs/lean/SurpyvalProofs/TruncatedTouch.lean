import SurpyvalProofs.TruncatedOneTime

/-!
# Ranges that touch at one time from both sides

**Theorem 4** of `docs/proofs/truncated.rst`, for every law that is `Steep`: the seven families, and each of
them with a known hazard ratio (its part of **Theorem 21**).

`s* = e* = c`, no row is a failure at a known time, and one window `(lw, rw]` with `c` inside starts no later
and ends no later than those of the ranges that end at `c`, and starts no earlier and ends no earlier than
those of the ranges that start there. `T` is the best split of the weights `u` and `v` of the two kinds.

* `touch_le`: no member is above `T`.
* `touch_near`: members come as near to it as one likes.
* `touch_no_best`: there is no highest point, unless every row fills one of the two sides of `c` in that one window.
* `touch_best_iff`, `touch_curve`: then the highest points are the members that give the sides the shares `u`
  and `v`, and for every large `a` there is one.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedTouch

open TruncatedDefinitions TruncatedGather TruncatedOneTime

/-- The row is all that the window `(lw, rw]` has on one side of `c`. -/
def Fills (c : ℝ) (lw rw : EReal) (row : LineRow) : Prop :=
  row.l = lw ∧ row.r = rw ∧ (row.seen = .within lw c ∨ row.seen = .within c rw)

/-- What Theorem 4 asks of the data. -/
structure Touch {ι : Type*} (D : ι → LineRow) (c : ℝ) (lw rw : EReal) : Prop where
  data : Data D
  known : ¬ SomeKnown D
  start : lastStart D = c
  stop : firstEnd D = c
  before : lw < c
  after : (c : EReal) < rw
  ends : ∀ i, (D i).EndsAt c → lw ≤ (D i).l ∧ rw ≤ (D i).r
  starts : ∀ i, (D i).StartsAt c → (D i).l ≤ lw ∧ (D i).r ≤ rw

section

variable {ι : Type*} [Fintype ι]

open Classical in
/-- The weight of the ranges that end at `c`, inside their windows. -/
noncomputable def endWeight (D : ι → LineRow) (c : ℝ) : ℝ := ∑ i, if (D i).EndsAt c then (D i).n else 0

open Classical in
/-- The weight of those that start there, inside theirs. -/
noncomputable def startWeight (D : ι → LineRow) (c : ℝ) : ℝ := ∑ i, if (D i).StartsAt c then (D i).n else 0

/-- The best split of two weights. -/
noncomputable def split (u v : ℝ) : ℝ := u * log (u / (u + v)) + v * log (v / (u + v))

end

/-! ## Two inequalities -/

/-- The share before `c` only rises when the window starts and ends earlier. -/
lemma share_rises {L C R L' R' : ℝ} (h1 : L' ≤ L) (h2 : L < C) (h3 : C < R') (h4 : R' ≤ R) :
    (C - L) / (R - L) ≤ (C - L') / (R' - L') ∧ (L' < L ∨ R' < R → (C - L) / (R - L) < (C - L') / (R' - L')) := by
  have p1 : 0 < R - L := by linarith
  have p2 : 0 < R' - L' := by linarith
  have q1 : 0 ≤ (C - L) * (R - R') := mul_nonneg (by linarith) (by linarith)
  have q2 : 0 ≤ (L - L') * (R' - C) := mul_nonneg (by linarith) (by linarith)
  have q3 : 0 ≤ (L - L') * (R - R') := mul_nonneg (by linarith) (by linarith)
  constructor
  · rw [div_le_div_iff₀ p1 p2]; nlinarith
  · intro h
    rw [div_lt_div_iff₀ p1 p2]
    rcases h with h | h
    · have : 0 < (L - L') * (R' - C) := mul_pos (by linarith) (by linarith)
      nlinarith
    · have : 0 < (C - L) * (R - R') := mul_pos (by linarith) (by linarith)
      nlinarith

/-- No split of the shares is better than that of the weights, and every other one is worse. -/
lemma split_best {u v w : ℝ} (hu : 0 < u) (hv : 0 < v) (h0 : 0 < w) (h1 : w < 1) :
    u * log w + v * log (1 - w) ≤ split u v ∧ (w ≠ u / (u + v) → u * log w + v * log (1 - w) < split u v) := by
  have hs : 0 < u + v := by linarith
  have h2 : 0 < 1 - w := by linarith
  have key : ∀ x y : ℝ, 0 < x → 0 < y → log x - log y ≤ x / y - 1 ∧ (x ≠ y → log x - log y < x / y - 1) := fun x y hx hy => by
    rw [← log_div hx.ne' hy.ne']
    exact ⟨log_le_sub_one_of_pos (div_pos hx hy), fun h => log_lt_sub_one_of_pos (div_pos hx hy) fun e => h ((div_eq_one_iff_eq hy.ne').mp e)⟩
  have hx : 0 < u / (u + v) := by positivity
  have hy : 0 < v / (u + v) := by positivity
  have k1 := key w (u / (u + v)) h0 hx
  have k2 := key (1 - w) (v / (u + v)) h2 hy
  have e : u * (w / (u / (u + v)) - 1) + v * ((1 - w) / (v / (u + v)) - 1) = 0 := by field_simp; ring
  constructor
  · have a1 := mul_le_mul_of_nonneg_left k1.1 hu.le
    have a2 := mul_le_mul_of_nonneg_left k2.1 hv.le
    unfold split; linarith
  · intro h
    have a1 := mul_lt_mul_of_pos_left (k1.2 h) hu
    have a2 := mul_le_mul_of_nonneg_left k2.1 hv.le
    unfold split; linarith

variable {L : Law} {ι : Type*} [Fintype ι] {D : ι → LineRow} {c : ℝ} {lw rw : EReal}

/-! ## The rows -/

/-- The share of `(lw, c]` in `(lw, rw]`. -/
noncomputable def share (L : Law) (c : ℝ) (lw rw : EReal) (a b : ℝ) : ℝ := L.chance a b lw c / L.chance a b lw rw

lemma share_mem (h1 : lw < c) (h2 : (c : EReal) < rw) {a : ℝ} (ha : 0 < a) (b : ℝ) : 0 < share L c lw rw a b ∧ share L c lw rw a b < 1 := by
  have p := L.chance_pos ha b h1
  have q := L.chance_pos ha b (h1.trans h2)
  refine ⟨div_pos p q, (div_lt_one q).mpr ?_⟩
  have := L.upTo_strictMono ha b h2
  unfold Law.chance; linarith

lemma one_sub_share (h1 : lw < c) (h2 : (c : EReal) < rw) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    1 - share L c lw rw a b = L.chance a b c rw / L.chance a b lw rw := by
  have q := (L.chance_pos ha b (h1.trans h2)).ne'
  unfold share; field_simp; unfold Law.chance; ring

lemma not_both {row : LineRow} (h : row.Legal) (h1 : row.EndsAt c) (h2 : row.StartsAt c) (h0 : ∀ y, row.seen ≠ .at y) : False := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact h0 y rfl
  | within p q =>
    obtain ⟨e1, -⟩ := h1; obtain ⟨e2, -⟩ := h2
    simp only [LineRow.stops, LineRow.starts] at e1 e2
    exact absurd h.2.2.1 (by rw [e1, e2]; exact lt_irrefl _)

open Classical in
/-- What a row adds at most, by the share `w`. -/
noncomputable def ceiling (c w : ℝ) (row : LineRow) : ℝ :=
  (if row.EndsAt c then row.n else 0) * log w + (if row.StartsAt c then row.n else 0) * log (1 - w)

lemma add_le_ceiling (hT : Touch D c lw rw) {a : ℝ} (ha : 0 < a) (b : ℝ) (i : ι) :
    L.add a b (D i) ≤ ceiling c (share L c lw rw a b) (D i) ∧
      (¬ Fills c lw rw (D i) → L.add a b (D i) < ceiling c (share L c lw rw a b) (D i)) := by
  classical
  have hl := hT.data.legal i; have hs := hT.data.speaks i
  have hE := hT.ends i; have hS := hT.starts i
  have hb : (D i).EndsAt c → (D i).StartsAt c → False := fun h1 h2 => not_both hl h1 h2 fun y e => hT.known ⟨i, y, e⟩
  have h0 : ∀ y, (D i).seen ≠ .at y := fun y e => hT.known ⟨i, y, e⟩
  have hw0 := share_mem (L := L) hT.before hT.after ha b
  have e1 := one_sub_share (L := L) hT.before hT.after ha b
  have m := L.upTo_strictMono ha b
  revert hl hs hE hS hb h0
  generalize D i = row
  obtain ⟨seen, l, r, n⟩ := row
  intro hl hs hE hS hb h0
  cases seen with
  | «at» y => exact absurd rfl (h0 y)
  | within p q =>
    obtain ⟨hn, h1, h2, h3⟩ := hl
    have pw := L.chance_pos ha b ((h1.trans_lt h2).trans_le h3)
    have ps := L.chance_pos ha b h2
    have eadd : L.add a b ⟨.within p q, l, r, n⟩ = n * log (L.chance a b p q / L.chance a b l r) := by
      rw [log_div ps.ne' pw.ne']; rfl
    have hn : 0 < n := hn
    by_cases c1 : LineRow.EndsAt c ⟨.within p q, l, r, n⟩
    · have c2 : ¬ LineRow.StartsAt c ⟨.within p q, l, r, n⟩ := fun h => hb c1 h
      obtain ⟨k1, k2⟩ := hE c1
      obtain ⟨rfl, hr⟩ := id c1
      simp only [LineRow.stops] at hr h2 h3 c1 c2 hb hS hE eadd ps ⊢
      have g1 : L.chance a b p c / L.chance a b l r ≤ L.chance a b l c / L.chance a b l r := by
        have := L.chance_mono ha b h1 (le_refl (c : EReal)); gcongr
      have g2 := share_rises (m.monotone k1) (m (h1.trans_lt h2)) (m hT.after) (m.monotone k2)
      have hc : ceiling c (share L c lw rw a b) ⟨.within p c, l, r, n⟩ = n * log (share L c lw rw a b) := by
        simp [ceiling, c1, c2]
      rw [hc, eadd]
      refine ⟨?_, fun hf => ?_⟩
      · exact mul_le_mul_of_nonneg_left (log_le_log (div_pos ps pw) (g1.trans g2.1)) hn.le
      · refine mul_lt_mul_of_pos_left (log_lt_log (div_pos ps pw) ?_) hn
        by_cases c3 : l < p
        · refine lt_of_lt_of_le ?_ g2.1
          have : L.chance a b p c < L.chance a b l c := by have := m c3; unfold Law.chance; linarith
          change _ < L.chance a b l c / L.chance a b l r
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
        have g1 : L.chance a b c q / L.chance a b l r ≤ L.chance a b c r / L.chance a b l r := by
          have := L.chance_mono ha b (le_refl (c : EReal)) h3; gcongr
        have g2 := share_rises (neg_le_neg (m.monotone k2)) (neg_lt_neg (m (h2.trans_le h3))) (neg_lt_neg (m hT.before)) (neg_le_neg (m.monotone k1))
        have f1 : L.chance a b c r / L.chance a b l r = (-L.upTo a b c - -L.upTo a b r) / (-L.upTo a b l - -L.upTo a b r) := by
          unfold Law.chance; congr 1 <;> ring
        have f2 : 1 - share L c lw rw a b = (-L.upTo a b c - -L.upTo a b rw) / (-L.upTo a b lw - -L.upTo a b rw) := by
          rw [e1]; unfold Law.chance; congr 1 <;> ring
        rw [← f1, ← f2] at g2
        have hc : ceiling c (share L c lw rw a b) ⟨.within c q, l, r, n⟩ = n * log (1 - share L c lw rw a b) := by
          simp [ceiling, c1, c2]
        rw [hc, eadd]
        refine ⟨?_, fun hf => ?_⟩
        · exact mul_le_mul_of_nonneg_left (log_le_log (div_pos ps pw) (g1.trans g2.1)) hn.le
        · refine mul_lt_mul_of_pos_left (log_lt_log (div_pos ps pw) ?_) hn
          by_cases c3 : q < r
          · refine lt_of_lt_of_le ?_ g2.1
            have : L.chance a b c q < L.chance a b c r := by have := m c3; unfold Law.chance; linarith
            gcongr
          · obtain rfl : q = r := le_antisymm h3 (not_lt.mp c3)
            refine g2.2 ?_
            by_contra hcon
            push Not at hcon
            have e2 : q = rw := le_antisymm k2 (m.le_iff_le.mp (neg_le_neg_iff.mp hcon.1))
            have e3 : l = lw := le_antisymm k1 (m.le_iff_le.mp (neg_le_neg_iff.mp hcon.2))
            exact hf ⟨e3, e2, Or.inr (by simp [e2])⟩
      · have hneg : L.add a b ⟨.within p q, l, r, n⟩ < 0 := add_range_neg ha b hn h1 h2 h3 hs
        have hc : ceiling c (share L c lw rw a b) ⟨.within p q, l, r, n⟩ = 0 := by simp [ceiling, c1, c2]
        rw [hc]; exact ⟨hneg.le, fun _ => hneg⟩

lemma sum_ceiling (w : ℝ) : ∑ i, ceiling c w (D i) = endWeight D c * log w + startWeight D c * log (1 - w) := by
  simp only [ceiling, Finset.sum_add_distrib, ← Finset.sum_mul, endWeight, startWeight]

lemma both_weights_pos (hD : Data D) (hs : lastStart D = c) (he : firstEnd D = c) : 0 < endWeight D c ∧ 0 < startWeight D c := by
  classical
  haveI := hD.nonempty
  have hn : ∀ i, 0 < (D i).n := fun i => (hD.legal i).1
  constructor
  · obtain ⟨i, hi⟩ := exists_eq_ciInf_of_finite (f := fun i => insideEnd (D i))
    have h : insideEnd (D i) = c := hi.trans he
    have : (D i).EndsAt c := by
      unfold insideEnd at h
      split_ifs at h with h1
      · exact ⟨h, h ▸ h1⟩
      · exact absurd h (by simp)
    exact Finset.sum_pos' (fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]) ⟨i, Finset.mem_univ i, by simp [this, hn i]⟩
  · obtain ⟨i, hi⟩ := exists_eq_ciSup_of_finite (f := fun i => insideStart (D i))
    have h : insideStart (D i) = c := hi.trans hs
    have : (D i).StartsAt c := by
      unfold insideStart at h
      split_ifs at h with h1
      · exact ⟨h, h ▸ h1⟩
      · exact absurd h (by simp)
    exact Finset.sum_pos' (fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]) ⟨i, Finset.mem_univ i, by simp [this, hn i]⟩

lemma weights_pos (hT : Touch D c lw rw) : 0 < endWeight D c ∧ 0 < startWeight D c := both_weights_pos hT.data hT.start hT.stop

/-! ## Theorem 4 -/

/-- **Theorem 4: no member is above `T`.** For every law. -/
theorem touch_le (L : Law) (hT : Touch D c lw rw) {a : ℝ} (ha : 0 < a) (b : ℝ) : L.lik D a b ≤ split (endWeight D c) (startWeight D c) := by
  have hw := share_mem (L := L) hT.before hT.after ha b
  obtain ⟨hu, hv⟩ := weights_pos hT
  calc L.lik D a b ≤ ∑ i, ceiling c (share L c lw rw a b) (D i) := Finset.sum_le_sum fun i _ => (add_le_ceiling hT ha b i).1
    _ = _ := sum_ceiling _
    _ ≤ _ := (split_best hu hv hw.1 hw.2).1

/-- With a row that fills no side of the window every member is below `T`. -/
lemma touch_lt (L : Law) (hT : Touch D c lw rw) (hf : ¬ ∀ i, Fills c lw rw (D i)) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    L.lik D a b < split (endWeight D c) (startWeight D c) := by
  push Not at hf
  obtain ⟨i, hi⟩ := hf
  have hw := share_mem (L := L) hT.before hT.after ha b
  obtain ⟨hu, hv⟩ := weights_pos hT
  calc L.lik D a b < ∑ i, ceiling c (share L c lw rw a b) (D i) :=
        Finset.sum_lt_sum (fun i _ => (add_le_ceiling hT ha b i).1) ⟨i, Finset.mem_univ i, (add_le_ceiling hT ha b i).2 hi⟩
    _ = _ := sum_ceiling _
    _ ≤ _ := (split_best hu hv hw.1 hw.2).1

/-- **`T` is reached in the limit** (also a part of Theorem 1): wherever ranges touch at `c` from both sides and no row is a failure at a known time. -/
theorem touch_tends (hL : L.Steep) (hD : Data D) (h0 : ¬ SomeKnown D) (hx : Explains D c) (hu : 0 < endWeight D c) (hv : 0 < startWeight D c) :
    ∃ z, Tendsto (fun a => L.lik D a (shift z c a)) atTop (𝓝 (split (endWeight D c) (startWeight D c))) := by
  classical
  set u := endWeight D c with hu'
  set v := startWeight D c with hv'
  -- the place at which the law has the share `u / (u + v)` before it
  obtain ⟨z, hz⟩ : ∃ z, L.F z = u / (u + v) := by
    have h1 : 0 < u / (u + v) := by positivity
    have h2 : u / (u + v) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
    obtain ⟨x, hx⟩ := (L.low.eventually (gt_mem_nhds h1)).exists
    obtain ⟨y, hy⟩ := (L.high.eventually (lt_mem_nhds h2)).exists
    exact mem_range_of_exists_le_of_exists_ge L.cont_F ⟨x, hx.le⟩ ⟨y, hy.le⟩
  have lim : ∀ i, Tendsto (fun a => L.add a (shift z c a) (D i)) atTop (𝓝 (ceiling c (L.F z) (D i))) := fun i => by
    have hl := hD.legal i; have hx := explains_iff.mp hx i
    have h0 : ∀ y, (D i).seen ≠ .at y := fun y e => h0 ⟨i, y, e⟩
    revert hl hx h0
    generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    intro hl hx h0
    cases seen with
    | «at» y => exact absurd rfl (h0 y)
    | within p q =>
      have := add_range_tends hL z n hl.2.1 hl.2.2.1 hl.2.2.2 hx.1 hx.2
      have e : ceiling c (L.F z) ⟨.within p q, l, r, n⟩ = n * log (shareAt L z c p q l r) := by
        have e1 : LineRow.EndsAt c ⟨.within p q, l, r, n⟩ ↔ q = c ∧ q < r :=
          ⟨fun h => ⟨h.1, by have := h.1; simp only [LineRow.stops] at this; rw [this]; exact h.2⟩, fun h => ⟨h.1, h.1 ▸ h.2⟩⟩
        have e2 : LineRow.StartsAt c ⟨.within p q, l, r, n⟩ ↔ p = c ∧ l < p :=
          ⟨fun h => ⟨h.1, by have := h.1; simp only [LineRow.starts] at this; rw [this]; exact h.2⟩, fun h => ⟨h.1, h.1 ▸ h.2⟩⟩
        unfold ceiling shareAt
        simp only [e1, e2]
        by_cases k1 : q = c ∧ q < r
        · have k2 : ¬ (p = c ∧ l < p) := fun h => absurd hl.2.2.1 (by rw [k1.1, h.1]; exact lt_irrefl _)
          simp only [if_pos k1, if_neg k2]; ring
        · by_cases k2 : p = c ∧ l < p
          · simp only [if_neg k1, if_pos k2]; ring
          · simp only [if_neg k1, if_neg k2, log_one]; ring
      rw [e]; exact this
  have sum := tendsto_finsetSum Finset.univ fun i _ => lim i
  rw [sum_ceiling, hz, ← hu', ← hv'] at sum
  have e1 : 1 - u / (u + v) = v / (u + v) := by have : u + v ≠ 0 := by positivity
                                                field_simp; ring
  rw [e1] at sum
  exact ⟨z, sum⟩

theorem touch_near (hL : L.Steep) (hD : Data D) (h0 : ¬ SomeKnown D) (hx : Explains D c) (hu : 0 < endWeight D c) (hv : 0 < startWeight D c) {e : ℝ} (he : 0 < e) :
    ∃ a b, 0 < a ∧ split (endWeight D c) (startWeight D c) - e < L.lik D a b := by
  obtain ⟨z, sum⟩ := touch_tends hL hD h0 hx hu hv
  obtain ⟨a, ha, h5⟩ := ((eventually_gt_atTop 0).and (sum.eventually_const_lt (sub_lt_self _ he))).exists
  exact ⟨a, _, ha, h5⟩

lemma Touch.explains (hT : Touch D c lw rw) : Explains D c := ⟨hT.start.le, hT.stop.ge⟩

/-- **Theorem 4: there is no highest point**, unless every row fills one of the two sides of `c` in the one window. -/
theorem touch_no_best (hL : L.Steep) (hT : Touch D c lw rw) (hf : ¬ ∀ i, Fills c lw rw (D i)) : ¬ L.HasBest D := by
  rintro ⟨a, b, ha, hb⟩
  obtain ⟨hu, hv⟩ := weights_pos hT
  have h1 := touch_lt L hT hf ha b
  obtain ⟨a', b', ha', h2⟩ := touch_near hL hT.data hT.known hT.explains hu hv (sub_pos.mpr h1)
  exact absurd (hb a' b' ha') (not_le.mpr (by linarith))

/-- With every row a side of the window the log-likelihood goes by the share alone. -/
lemma lik_of_fills (hT : Touch D c lw rw) (hf : ∀ i, Fills c lw rw (D i)) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    L.lik D a b = endWeight D c * log (share L c lw rw a b) + startWeight D c * log (1 - share L c lw rw a b) := by
  classical
  rw [← sum_ceiling]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := hf i
  revert h
  generalize D i = row
  obtain ⟨seen, l, r, n⟩ := row
  rintro ⟨rfl, rfl, h⟩
  have q := L.chance_pos ha b (hT.before.trans hT.after)
  simp only at h
  rcases h with rfl | rfl
  · have c1 : LineRow.EndsAt c ⟨.within l c, l, r, n⟩ := ⟨rfl, hT.after⟩
    have c2 : ¬ LineRow.StartsAt c ⟨.within l c, l, r, n⟩ := fun h => absurd h.2 (by rw [← h.1]; exact lt_irrefl _)
    simp only [ceiling, c1, c2, ite_true, ite_false, zero_mul, add_zero, share]
    rw [log_div (L.chance_pos ha b hT.before).ne' q.ne']; rfl
  · have c1 : ¬ LineRow.EndsAt c ⟨.within c r, l, r, n⟩ := fun h => absurd h.2 (by rw [← h.1]; exact lt_irrefl _)
    have c2 : LineRow.StartsAt c ⟨.within c r, l, r, n⟩ := ⟨rfl, hT.before⟩
    simp only [ceiling, c1, c2, ite_true, ite_false, zero_mul, zero_add]
    rw [one_sub_share hT.before hT.after ha b, log_div (L.chance_pos ha b hT.after).ne' q.ne']; rfl

/-- For every large `a` some `b` gives the side before `c` any share that is asked for. -/
lemma share_reached (h1 : lw < c) (h2 : (c : EReal) < rw) {w : ℝ} (h0 : 0 < w) (hw : w < 1) :
    ∃ A, ∀ a, A < a → 0 < a ∧ ∃ b, share L c lw rw a b = w := by
  have lim : ∀ z, Tendsto (fun a => share L c lw rw a (shift z c a)) atTop (𝓝 (L.F z)) := fun z => by
    have v : Tendsto (fun a => L.chance a (shift z c a) lw c) atTop (𝓝 (L.F z - 0)) := by
      refine Tendsto.sub ?_ (upTo_before z h1)
      simp only [upTo_at]; exact tendsto_const_nhds
    have q : Tendsto (fun a => L.chance a (shift z c a) lw rw) atTop (𝓝 (1 - 0)) := (upTo_after z h2).sub (upTo_before z h1)
    simpa [share, Pi.div_def] using v.div q (by norm_num)
  obtain ⟨x, hx⟩ := (L.low.eventually (gt_mem_nhds h0)).exists
  obtain ⟨y, hy⟩ := (L.high.eventually (lt_mem_nhds hw)).exists
  obtain ⟨A, hA⟩ := eventually_atTop.mp ((eventually_gt_atTop 0).and (((lim x).eventually (gt_mem_nhds hx)).and ((lim y).eventually (lt_mem_nhds hy))))
  refine ⟨A, fun a ha => ?_⟩
  obtain ⟨ha0, k1, k2⟩ := hA a ha.le
  refine ⟨ha0, ?_⟩
  have cu : ∀ e : EReal, Continuous fun b => L.upTo a b e := fun e => by
    induction e with
    | bot => exact continuous_const
    | top => exact continuous_const
    | coe x => exact L.cont_F.comp (by fun_prop)
  have cont : Continuous fun b => share L c lw rw a b :=
    ((cu _).sub (cu _)).div ((cu _).sub (cu _)) fun b => (L.chance_pos ha0 b (h1.trans h2)).ne'
  exact mem_range_of_exists_le_of_exists_ge cont ⟨_, k1.le⟩ ⟨_, k2.le⟩

/-- **Theorem 4, every row a side of the window:** a member is a highest point exactly if it gives the two sides the shares of the weights. -/
theorem touch_best_iff (L : Law) (hT : Touch D c lw rw) (hf : ∀ i, Fills c lw rw (D i)) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    L.IsBest D a b ↔ share L c lw rw a b = endWeight D c / (endWeight D c + startWeight D c) := by
  obtain ⟨hu, hv⟩ := weights_pos hT
  set u := endWeight D c
  set v := startWeight D c
  have h1 : 0 < u / (u + v) := by positivity
  have h2 : u / (u + v) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
  have eq : ∀ a b, 0 < a → share L c lw rw a b = u / (u + v) → L.lik D a b = split u v := fun a b ha h => by
    rw [lik_of_fills hT hf ha b, h]
    have e1 : 1 - u / (u + v) = v / (u + v) := by have : u + v ≠ 0 := by positivity
                                                  field_simp; ring
    rw [e1]; rfl
  constructor
  · intro hb
    by_contra hne
    have hw := share_mem (L := L) hT.before hT.after ha b
    have h3 := (split_best hu hv hw.1 hw.2).2 hne
    rw [← lik_of_fills hT hf ha b] at h3
    obtain ⟨A, hA⟩ := share_reached (L := L) hT.before hT.after h1 h2
    obtain ⟨ha', b', hb'⟩ := hA (A + 1) (lt_add_one A)
    have := hb.2 _ b' ha'
    rw [eq _ _ ha' hb'] at this
    linarith
  · intro h
    refine ⟨ha, fun a' b' ha' => ?_⟩
    rw [eq a b ha h]; exact touch_le L hT ha' b'

/-- **And there is a whole curve of them:** one for every large `a`. -/
theorem touch_curve (L : Law) (hT : Touch D c lw rw) (hf : ∀ i, Fills c lw rw (D i)) : ∃ A, ∀ a, A < a → ∃ b, L.IsBest D a b := by
  obtain ⟨hu, hv⟩ := weights_pos hT
  obtain ⟨A, hA⟩ := share_reached (L := L) hT.before hT.after (w := endWeight D c / (endWeight D c + startWeight D c)) (by positivity)
    ((div_lt_one (by positivity)).mpr (by linarith))
  exact ⟨A, fun a ha => by obtain ⟨h, b, hb⟩ := hA a ha; exact ⟨b, (touch_best_iff L hT hf h b).mpr hb⟩⟩

/-- **Theorem 4 for the page's laws**, whole. -/
theorem families_touch (F : Family) (hT : Touch D c lw rw) :
    (∀ a b, 0 < a → F.law.lik D a b ≤ split (endWeight D c) (startWeight D c)) ∧ (F.law.HasBest D ↔ ∀ i, Fills c lw rw (D i)) :=
  ⟨fun _ b ha => touch_le _ hT ha b, fun h => by_contra fun hf => touch_no_best F.steep hT hf h, fun hf => by
    obtain ⟨A, hA⟩ := touch_curve F.law hT hf
    obtain ⟨b, hb⟩ := hA (A + 1) (lt_add_one A)
    exact ⟨_, b, hb⟩⟩

/-- **Theorem 21, its part on Theorem 4.** With a known hazard ratio nothing changes. -/
theorem ratio_touch (F : Family) {rho : ℝ} (hr : 0 < rho) (hT : Touch D c lw rw) :
    (∀ a b, 0 < a → (F.law.ratio rho hr).lik D a b ≤ split (endWeight D c) (startWeight D c)) ∧
      ((F.law.ratio rho hr).HasBest D ↔ ∀ i, Fills c lw rw (D i)) :=
  ⟨fun _ b ha => touch_le _ hT ha b, fun h => by_contra fun hf => touch_no_best (F.steep.ratio hr) hT hf h, fun hf => by
    obtain ⟨A, hA⟩ := touch_curve (F.law.ratio rho hr) hT hf
    obtain ⟨b, hb⟩ := hA (A + 1) (lt_add_one A)
    exact ⟨_, b, hb⟩⟩

end Surpyval.TruncatedTouch

#print axioms Surpyval.TruncatedTouch.touch_le
#print axioms Surpyval.TruncatedTouch.touch_near
#print axioms Surpyval.TruncatedTouch.touch_no_best
#print axioms Surpyval.TruncatedTouch.touch_best_iff
#print axioms Surpyval.TruncatedTouch.touch_curve
#print axioms Surpyval.TruncatedTouch.families_touch
#print axioms Surpyval.TruncatedTouch.ratio_touch
