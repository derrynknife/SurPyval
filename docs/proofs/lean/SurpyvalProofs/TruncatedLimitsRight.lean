import SurpyvalProofs.TruncatedLimits

/-!
# With the top of the law far below every age

Case 2 of the proof of Theorem 1 of `docs/proofs/truncated.rst`. The members go out as in `Far`, their hazard tending to `H`.
With `H > 0` a row in a window with a start adds what it adds under the density `exp (-H y)` (`add_tends_fall`), with `H = 0`
in a window with two ends what it adds under the flat law (`add_tends_flat`, which serves the flat members too). A row with a
start inside a window without one, and with `H = 0` one with an end inside a window without one, adds minus infinity
(`add_no_start`, `add_no_end`). So the log-likelihood is in the end no higher than a limit of the page (`far_ceiling`).
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLimitsRight

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedLosses TruncatedEnough TruncatedTouch TruncatedLimits

variable {L : Law}

/-- A row in its order. A failure at a known time can be at either end of its window, so that the mirror image is one too. -/
structure Fair (row : LineRow) : Prop where
  weight : 0 < row.n
  first : row.l ≤ row.starts
  order : row.starts ≤ row.stops
  last : row.stops ≤ row.r
  window : row.l < row.r
  range : ∀ p s, row.seen = .within p s → p < s

lemma _root_.Surpyval.LineRow.Legal.fair {row : LineRow} (h : row.Legal) : Fair row := by
  obtain ⟨o1, o2, o3, o4⟩ := legal_order h
  refine ⟨h.1, o1, o2, o3, ?_, o4⟩
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact h.2.1.trans_le h.2.2
  | within p q => exact (h.2.1.trans_lt h.2.2.1).trans_le h.2.2.2

lemma flip_starts (row : LineRow) : row.flip.starts = -row.stops := by
  obtain ⟨seen, l, r, n⟩ := row; cases seen <;> simp [LineRow.flip, LineRow.starts, LineRow.stops]

lemma flip_stops (row : LineRow) : row.flip.stops = -row.starts := by
  obtain ⟨seen, l, r, n⟩ := row; cases seen <;> simp [LineRow.flip, LineRow.starts, LineRow.stops]

lemma Fair.flip {row : LineRow} (h : Fair row) : Fair row.flip where
  weight := h.weight
  first := by rw [flip_starts]; exact EReal.neg_le_neg_iff.mpr h.last
  order := by rw [flip_starts, flip_stops]; exact EReal.neg_le_neg_iff.mpr h.order
  last := by rw [flip_stops]; exact EReal.neg_le_neg_iff.mpr h.first
  window := EReal.neg_lt_neg_iff.mpr h.window
  range p s e := by
    have h := h.range
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => simp [LineRow.flip] at e
    | within p' s' =>
      simp only [LineRow.flip, LineSeen.within.injEq] at e
      rw [← e.1, ← e.2]; exact EReal.neg_lt_neg_iff.mpr (h p' s' rfl)

lemma Fair.seen_pos {row : LineRow} (h : Fair row) {a : ℝ} (ha : 0 < a) (b : ℝ) : 0 < L.seen a b row.seen := by
  cases es : row.seen with
  | «at» y => exact L.dens_pos ha b y
  | within p q => exact L.chance_pos ha b (h.range p q es)

/-- Every range is at most what is after its start, and at most 1. -/
lemma add_le_zero {row : LineRow} (h : Fair row) (hk : ∀ y, row.seen ≠ .at y) {a : ℝ} (ha : 0 < a) (b : ℝ) : L.add a b row ≤ 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd rfl (hk y)
  | within p q => exact mul_nonpos_of_nonneg_of_nonpos h.weight.le (sub_nonpos.mpr (log_le_log (L.chance_pos ha b (h.range p q rfl)) (L.chance_mono ha b h.first h.last)))

/-! ## Limits of single rows -/

section
variable {α : Type*} {u : Filter α} {a b : α → ℝ}

/-- The log of a ratio that tends to 0. -/
lemma add_atBot {row : LineRow} (h : Fair row) (h0 : ∀ᶠ k in u, 0 < a k)
    (ht : Tendsto (fun k => L.seen (a k) (b k) row.seen / L.chance (a k) (b k) row.l row.r) u (𝓝 0)) : Tendsto (fun k => L.add (a k) (b k) row) u atBot := by
  have h1 : Tendsto (fun k => L.seen (a k) (b k) row.seen / L.chance (a k) (b k) row.l row.r) u (𝓝[>] 0) :=
    tendsto_nhdsWithin_iff.mpr ⟨ht, h0.mono fun k hk => div_pos (h.seen_pos hk _) (L.chance_pos hk _ h.window)⟩
  refine ((tendsto_log_nhdsGT_zero.comp h1).const_mul_atBot h.weight).congr' ?_
  filter_upwards [h0] with k hk
  simp only [Function.comp_apply, Law.add]
  rw [log_div (h.seen_pos hk _).ne' (L.chance_pos hk _ h.window).ne']

/-- The log of a ratio, seen by a measure of its own. -/
lemma add_tends {row : LineRow} (h : Fair row) (h0 : ∀ᶠ k in u, 0 < a k) {g : α → ℝ} (hg : ∀ᶠ k in u, 0 < g k) {s w : ℝ} (hs : 0 < s) (hw : 0 < w)
    (h1 : Tendsto (fun k => L.seen (a k) (b k) row.seen / g k) u (𝓝 s)) (h2 : Tendsto (fun k => L.chance (a k) (b k) row.l row.r / g k) u (𝓝 w)) :
    Tendsto (fun k => L.add (a k) (b k) row) u (𝓝 (row.n * (log s - log w))) := by
  refine (((h1.log hs.ne').sub (h2.log hw.ne')).const_mul row.n).congr' ?_
  filter_upwards [h0, hg] with k hk hgk
  have := h.seen_pos (L := L) hk (b k)
  have := L.chance_pos hk (b k) h.window
  rw [log_div (by positivity) hgk.ne', log_div (by positivity) hgk.ne']
  unfold Law.add; ring

/-! ## The hazard tends to `H` -/

lemma over_pos (x y : ℝ) (l : ℝ) : 0 < 1 - L.upTo x y l := sub_pos.mpr (L.F_lt_one _)

lemma rise_le (hT : Tame L) {a b c p : ℝ} (ha : 0 < a) (hcp : c ≤ p) : rise L a b c p ≤ haz L (a * p + b) * (a * (p - c)) := by
  rcases hcp.eq_or_lt with rfl | hcp
  · simp [rise]
  · have hz : a * c + b < a * p + b := by nlinarith
    have d : ∀ x, HasDerivAt (fun x => -log (1 - L.F x)) (haz L x) x := fun x =>
      (((L.deriv x).const_sub 1).log (sub_pos.mpr (L.F_lt_one x)).ne').neg.congr_deriv (by unfold haz; ring)
    obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ hz (fun x _ => (d x).continuousAt.continuousWithinAt) fun x _ => d x
    have h1 := hT.haz_mono hx.2.le
    rw [e, div_le_iff₀ (by linarith)] at h1
    unfold rise
    calc _ ≤ _ := by linarith
      _ ≤ haz L (a * p + b) * (a * p + b - (a * c + b)) := h1
      _ = _ := by ring

variable {H : ℝ}

lemma rise_tends (hT : Tame L) (hf : Far L u a b H) {c p : ℝ} (hcp : c ≤ p) : Tendsto (fun k => rise L (a k) (b k) c p) u (𝓝 (H * (p - c))) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' ((hf.rate c).mul_const (p - c)) ((hf.rate p).mul_const (p - c)) ?_ ?_
  · filter_upwards [hf.pos] with k hk
    have := rise_ge hT (b := b k) hk hcp; linarith
  · filter_upwards [hf.pos] with k hk
    have := rise_le hT (b := b k) hk hcp; linarith

/-- What is after an age, beside what is after an earlier one. -/
lemma over_tends (hT : Tame L) (hf : Far L u a b H) {l : ℝ} {e : EReal} (h : (l : EReal) ≤ e) :
    Tendsto (fun k => (1 - L.upTo (a k) (b k) e) / (1 - L.upTo (a k) (b k) l)) u (𝓝 (fade H e / exp (-(H * l)))) := by
  induction e with
  | bot => exact absurd h (by simp)
  | top => simpa using tendsto_const_nhds
  | coe y =>
    have := (continuous_exp.tendsto _).comp (rise_tends hT hf (EReal.coe_le_coe_iff.mp h)).neg
    rw [fade_coe, ← exp_sub, show -(H * y) - -(H * l) = -(H * (y - l)) by ring]
    refine this.congr fun k => ?_
    have h1 : 0 < 1 - L.F (a k * y + b k) := sub_pos.mpr (L.F_lt_one _)
    have h2 : 0 < 1 - L.F (a k * l + b k) := sub_pos.mpr (L.F_lt_one _)
    simp only [Function.comp_apply, rise, neg_sub, Law.upTo_coe]
    rw [exp_sub, exp_log h1, exp_log h2]

lemma chance_tends (hT : Tame L) (hf : Far L u a b H) {l : ℝ} {p q : EReal} (h1 : (l : EReal) ≤ p) (h2 : p ≤ q) :
    Tendsto (fun k => L.chance (a k) (b k) p q / (1 - L.upTo (a k) (b k) l)) u (𝓝 ((fade H p - fade H q) / exp (-(H * l)))) := by
  have := (over_tends hT hf h1).sub (over_tends hT hf (h1.trans h2))
  rw [← sub_div] at this
  exact this.congr fun k => by rw [← sub_div]; congr 1; unfold Law.chance; ring

lemma dens_tends (hT : Tame L) (hf : Far L u a b H) {l y : ℝ} (h : l ≤ y) :
    Tendsto (fun k => L.dens (a k) (b k) y / (1 - L.upTo (a k) (b k) l)) u (𝓝 (H * (exp (-(H * y)) / exp (-(H * l))))) := by
  have := (hf.rate y).mul (over_tends hT hf (EReal.coe_le_coe_iff.mpr h))
  refine this.congr fun k => ?_
  have h1 : 0 < 1 - L.F (a k * y + b k) := sub_pos.mpr (L.F_lt_one _)
  simp only [Law.dens, haz, Law.upTo_coe]
  field_simp

lemma fade_lt {H : ℝ} (hH : 0 < H) {p q : EReal} (h0 : p ≠ ⊥) (h : p < q) : fade H q < fade H p := by
  induction p with
  | bot => exact absurd rfl h0
  | top => exact absurd h not_top_lt
  | coe p =>
    induction q with
    | bot => exact absurd h not_lt_bot
    | top => exact exp_pos _
    | coe q => exact exp_lt_exp.mpr (by have := EReal.coe_lt_coe_iff.mp h; nlinarith)

lemma fallChance_pos {H : ℝ} (hH : 0 < H) {p q : EReal} (h0 : p ≠ ⊥) (h : p < q) : 0 < fallChance H p q := div_pos (sub_pos.mpr (fade_lt hH h0 h)) hH

/-- **A row in a window with a start**, `H > 0`. -/
lemma add_tends_fall (hT : Tame L) (hf : Far L u a b H) (hH : 0 < H) {row : LineRow} (h : Fair row) (hl : row.l ≠ ⊥) :
    Tendsto (fun k => L.add (a k) (b k) row) u (𝓝 (fallAdd H row)) := by
  obtain ⟨l, hl'⟩ : ∃ l : ℝ, row.l = l := ⟨row.l.toReal, (EReal.coe_toReal (h.window.trans_le le_top).ne hl).symm⟩
  have hc : 0 < H / exp (-(H * l)) := div_pos hH (exp_pos _)
  have w := fallChance_pos hH hl h.window
  have s : 0 < fallSeen H row.seen := by
    cases es : row.seen with
    | «at» y => exact exp_pos _
    | within p q =>
      have h1 : p ≠ ⊥ := by
        have := h.first; rw [hl', LineRow.starts, es] at this
        exact ((EReal.bot_lt_coe l).trans_le this).ne'
      exact fallChance_pos hH h1 (h.range p q es)
  have key := add_tends (L := L) (b := b) (g := fun k => 1 - L.upTo (a k) (b k) l) h hf.pos (.of_forall fun k => over_pos _ _ _) (mul_pos hc s) (mul_pos hc w) ?_ ?_
  · rw [log_mul hc.ne' s.ne', log_mul hc.ne' w.ne', add_sub_add_left_eq_sub] at key
    rwa [fallAdd, if_neg hl]
  · obtain ⟨seen, l', r, n⟩ := row
    obtain rfl : l' = l := hl'
    cases seen with
    | «at» y =>
      refine (dens_tends hT hf (EReal.coe_le_coe_iff.mp h.first)).congr' (.of_forall fun k => rfl) |>.trans_eq ?_
      congr 1; simp only [fallSeen]; ring
    | within p q =>
      refine (chance_tends hT hf h.first h.order).trans_eq ?_
      congr 1; simp only [fallSeen, fallChance]; field_simp; rfl
  · rw [hl']
    refine (chance_tends hT hf le_rfl (hl' ▸ h.window.le)).trans_eq ?_
    congr 1; simp only [fallChance]; field_simp

lemma upTo_one (hf : Far L u a b H) {e : EReal} (he : e ≠ ⊥) : Tendsto (fun k => L.upTo (a k) (b k) e) u (𝓝 1) := by
  induction e with
  | bot => exact absurd rfl he
  | top => simpa using tendsto_const_nhds
  | coe x => exact L.high.comp (hf.far x)

/-- What is seen from a finite start on is nothing in the end. -/
lemma seen_zero (hf : Far L u a b H) {row : LineRow} (h : Fair row) (hs : row.starts ≠ ⊥) : Tendsto (fun k => L.seen (a k) (b k) row.seen) u (𝓝 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    have := (hf.rate y).mul ((upTo_one hf (EReal.coe_ne_bot y)).const_sub 1)
    rw [sub_self, mul_zero] at this
    refine this.congr fun k => ?_
    have h1 : 0 < 1 - L.F (a k * y + b k) := sub_pos.mpr (L.F_lt_one _)
    simp only [Law.seen, Law.dens, haz, Law.upTo_coe]
    field_simp
  | within p q =>
    have hq : q ≠ ⊥ := fun e => by have := h.range p q rfl; simp [e] at this
    simpa [Law.seen, Law.chance, LineRow.starts] using (upTo_one hf hq).sub (upTo_one hf hs)

/-- **A start inside a window without one.** -/
lemma add_no_start (hf : Far L u a b H) {row : LineRow} (h : Fair row) (hl : row.l = ⊥) (hs : row.starts ≠ ⊥) : Tendsto (fun k => L.add (a k) (b k) row) u atBot := by
  refine add_atBot h hf.pos ?_
  have w : Tendsto (fun k => L.chance (a k) (b k) row.l row.r) u (𝓝 1) := by
    have := upTo_one hf (e := row.r) (by have := h.window; rw [hl] at this; exact this.ne')
    simpa [Law.chance, hl] using this
  simpa [Pi.div_def] using (seen_zero hf h hs).div w one_ne_zero

/-- **An end inside a window without one**, `H = 0`. -/
lemma add_no_end (hT : Tame L) (hf : Far L u a b 0) {row : LineRow} (h : Fair row) (hl : row.l ≠ ⊥) (hr : row.r = ⊤) (hs : row.stops ≠ ⊤) :
    Tendsto (fun k => L.add (a k) (b k) row) u atBot := by
  refine add_atBot h hf.pos ?_
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : r = ⊤ := hr
  obtain ⟨l, rfl⟩ : ∃ l : ℝ, l' = l := ⟨l'.toReal, (EReal.coe_toReal (h.window.trans_le le_top).ne hl).symm⟩
  have e : ∀ x y, L.chance x y l ⊤ = 1 - L.upTo x y l := fun x y => rfl
  simp only [e]
  cases seen with
  | «at» y => simpa [Law.seen] using dens_tends hT hf (EReal.coe_le_coe_iff.mp h.first)
  | within p q =>
    have h1 : p ≠ ⊥ := ((EReal.bot_lt_coe l).trans_le h.first).ne'
    have hpq := h.range p q rfl
    have := chance_tends hT hf h.first h.order
    induction p with
    | bot => exact absurd rfl h1
    | top => exact absurd hpq not_top_lt
    | coe p =>
      induction q with
      | bot => exact absurd hpq not_lt_bot
      | top => exact absurd rfl hs
      | coe q => simpa [Law.seen, LineRow.starts, LineRow.stops] using this

/-! ## Members that are flat over the windows -/

/-- The density is the same at all ages in the end, uniformly on bounded sets. -/
def Even (L : Law) (u : Filter α) (a b : α → ℝ) : Prop :=
  ∀ p q : ℝ, ∀ x : α → ℝ, (∀ k, x k ∈ Icc p q) → Tendsto (fun k => L.dens (a k) (b k) (x k) / L.dens (a k) (b k) p) u (𝓝 1)

lemma Even.chance (he : Even L u a b) (h0 : ∀ᶠ k in u, 0 < a k) (c : ℝ) {p q : ℝ} (h : p < q) :
    Tendsto (fun k => L.chance (a k) (b k) p q / L.dens (a k) (b k) c) u (𝓝 (q - p)) := by
  have ex : ∀ k, ∃ x ∈ Icc p q, 0 < a k → L.chance (a k) (b k) p q = L.dens (a k) (b k) x * (q - p) := fun k => by
    by_cases hk : 0 < a k
    · have d : ∀ x, HasDerivAt (fun x => L.F (a k * x + b k)) (L.dens (a k) (b k) x) x := fun x =>
        ((L.deriv (a k * x + b k)).comp x (((hasDerivAt_id x).const_mul (a k)).add_const (b k))).congr_deriv (by simp [Law.dens, mul_comm])
      obtain ⟨x, hx, e⟩ := exists_hasDerivAt_eq_slope _ _ h (fun x _ => (d x).continuousAt.continuousWithinAt) fun x _ => d x
      refine ⟨x, ⟨hx.1.le, hx.2.le⟩, fun _ => ?_⟩
      rw [e]; simp only [Law.chance, Law.upTo_coe]
      have : q - p ≠ 0 := by linarith
      field_simp
    · exact ⟨p, ⟨le_rfl, h.le⟩, fun h => absurd h hk⟩
  choose x hx hx' using ex
  -- through the least of all ages in question
  have h1 := he (min p c) (max q c) x fun k => ⟨(min_le_left _ _).trans (hx k).1, (hx k).2.trans (le_max_left _ _)⟩
  have h2 := he (min p c) (max q c) (fun _ => c) fun k => ⟨min_le_right _ _, le_max_right _ _⟩
  have := (h1.div h2 one_ne_zero).mul_const (q - p)
  rw [div_one, one_mul] at this
  refine this.congr' ?_
  filter_upwards [h0] with k hk
  have := (L.dens_pos hk (b k) (min p c)).ne'
  have := (L.dens_pos hk (b k) c).ne'
  rw [hx' k hk]; simp only [Pi.div_apply]; field_simp

/-- **A row in a window with two ends** under members that are flat in the end. -/
lemma add_tends_flat (he : Even L u a b) (h0 : ∀ᶠ k in u, 0 < a k) {row : LineRow} (h : Fair row) (hl : row.l ≠ ⊥) (hr : row.r ≠ ⊤) :
    Tendsto (fun k => L.add (a k) (b k) row) u (𝓝 (flatAdd row)) := by
  have hw := h.window
  obtain ⟨seen, l', r', n⟩ := row
  obtain ⟨l, rfl⟩ : ∃ l : ℝ, l' = l := ⟨l'.toReal, (EReal.coe_toReal (hw.trans_le le_top).ne hl).symm⟩
  obtain ⟨r, rfl⟩ : ∃ r : ℝ, r' = r := ⟨r'.toReal, (EReal.coe_toReal hr (bot_le.trans_lt hw).ne').symm⟩
  replace hw : l < r := EReal.coe_lt_coe_iff.mp hw
  rw [flatAdd, if_neg (by simp)]
  have g : ∀ᶠ k in u, 0 < L.dens (a k) (b k) l := h0.mono fun k hk => L.dens_pos hk _ _
  cases seen with
  | «at» y =>
    refine add_tends (L := L) h h0 g one_pos (show 0 < (r : EReal).toReal - (l : EReal).toReal from sub_pos.mpr hw) ?_ (he.chance h0 l hw)
    exact he l r (fun _ => y) fun k => ⟨EReal.coe_le_coe_iff.mp h.first, EReal.coe_le_coe_iff.mp h.last⟩
  | within p' q' =>
    have hpq := h.range p' q' rfl
    obtain ⟨p, rfl⟩ : ∃ p : ℝ, p' = p := ⟨p'.toReal, (EReal.coe_toReal (hpq.trans_le le_top).ne ((EReal.bot_lt_coe l).trans_le h.first).ne').symm⟩
    obtain ⟨q, rfl⟩ : ∃ q : ℝ, q' = q := ⟨q'.toReal, (EReal.coe_toReal (h.last.trans_lt (EReal.coe_lt_top r)).ne (bot_le.trans_lt hpq).ne').symm⟩
    have hpq := EReal.coe_lt_coe_iff.mp hpq
    exact add_tends (L := L) h h0 g (sub_pos.mpr hpq) (show 0 < (r : EReal).toReal - (l : EReal).toReal from sub_pos.mpr hw) (he.chance h0 l hpq) (he.chance h0 l hw)

lemma _root_.Surpyval.TruncatedLimits.Far.even_zero (hT : Tame L) (hf : Far L u a b 0) : Even L u a b := fun p q x hx => by
  have pt : ∀ y, p ≤ y → Tendsto (fun k => L.dens (a k) (b k) y / L.dens (a k) (b k) p) u (𝓝 1) := fun y hy => by
    have := (hf.even p y hy).mul (over_tends hT hf (EReal.coe_le_coe_iff.mpr hy))
    simp only [fade_coe, zero_mul, neg_zero, exp_zero, div_one, mul_one] at this
    refine this.congr' ?_
    filter_upwards [hf.pos] with k hk
    have h1 : 0 < 1 - L.F (a k * y + b k) := sub_pos.mpr (L.F_lt_one _)
    have h2 : 0 < 1 - L.F (a k * p + b k) := sub_pos.mpr (L.F_lt_one _)
    have := L.pos (a k * p + b k)
    simp only [Law.dens, haz, Law.upTo_coe]
    field_simp
  have hpq : ∀ k, p ≤ q := fun k => (hx k).1.trans (hx k).2
  rcases u.eq_or_neBot with rfl | hu
  · exact tendsto_bot
  have hpq := hpq hu.nonempty.some
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (pt q hpq) tendsto_const_nhds ?_ ?_
  · filter_upwards [hf.pos, (hf.far p).eventually_ge_atTop 0] with k hk hz
    have := L.dens_pos hk (b k) p
    have h1 : a k * p ≤ a k * x k := mul_le_mul_of_nonneg_left (hx k).1 hk.le
    have h2 : a k * x k ≤ a k * q := mul_le_mul_of_nonneg_left (hx k).2 hk.le
    refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (hT.falls ?_ ?_ ?_) hk.le) this.le
    · exact mem_Ici.mpr (by linarith)
    · exact mem_Ici.mpr (by linarith)
    · linarith
  · filter_upwards [hf.pos, (hf.far p).eventually_ge_atTop 0] with k hk hz
    have h1 : a k * p ≤ a k * x k := mul_le_mul_of_nonneg_left (hx k).1 hk.le
    rw [div_le_one (L.dens_pos hk _ _)]
    exact mul_le_mul_of_nonneg_left (hT.falls (mem_Ici.mpr hz) (mem_Ici.mpr (by linarith)) (by linarith)) hk.le

end

end Surpyval.TruncatedLimitsRight
