import SurpyvalProofs.TruncatedLimitsWhole

/-!
# The limits are reached, and when there is a highest point

The second half of **Theorem 1** of `docs/proofs/truncated.rst` and **Theorem 2**. `limitTop D` is the page's `B`.

* `limits_reached`: outside any closed box of the half-plane there are members as near to `B` as one likes;
* `ways_out` (**Theorem 1**): along members that leave every closed and bounded set of the half-plane the log-likelihood
  ends no higher than `B`, and there are such members along which it tends to `B`;
* `best_iff_limits`, `best_of_no_limit` (**Theorem 2**): there is a highest point exactly if some member is as high as `B`, and
  always if all four limits are ruled out.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLimitsReached

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedLosses TruncatedEnough TruncatedFour TruncatedTouch TruncatedLimits TruncatedLimitsRight
  TruncatedLimitsCeiling TruncatedLimitsWhole

variable {L : Law} {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- Outside any closed box of the half-plane there are members as near to `x` as one likes, or higher. -/
def Reached (L : Law) (D : ι → LineRow) (x : ℝ) : Prop := ∀ a0 A R y : ℝ, 0 < a0 → y < x → ∃ a b, 0 < a ∧ ¬ InBox a0 A R a b ∧ y < L.lik D a b

lemma reached_of_tends {α : Type*} {u : Filter α} [u.NeBot] {a b : α → ℝ} {x : ℝ} (h0 : ∀ᶠ k in u, 0 < a k) (hout : ∀ a0 A R, 0 < a0 → ∀ᶠ k in u, ¬ InBox a0 A R (a k) (b k))
    (h : Tendsto (fun k => L.lik D (a k) (b k)) u (𝓝 x)) : Reached L D x := fun a0 A R y ha hy => by
  obtain ⟨k, h1, h2, h3⟩ := (h0.and ((hout a0 A R ha).and (h.eventually (lt_mem_nhds hy)))).exists
  exact ⟨_, _, h1, h2, h3⟩

/-- `T`. -/
lemma touch_reached (hL : L.Steep) (hD : Data D) {c : ℝ} (hc : Touched D c) : Reached L D (split (endWeight D c) (startWeight D c)) := by
  obtain ⟨h1, h2⟩ := both_weights_pos hD hc.1 hc.2.1
  obtain ⟨z, hz⟩ := touch_tends hL hD hc.2.2 ⟨hc.1.le, hc.2.1.ge⟩ h1 h2
  exact reached_of_tends (u := atTop) (a := id) (eventually_gt_atTop 0) (fun a0 A R _ => (eventually_gt_atTop A).mono fun k hk h => absurd h.2.1 (not_le.mpr hk)) hz

/-- `A`. -/
lemma flat_reached (hD : Data D) (hA : FlatAllowed D) : Reached L D (flatValue D) := by
  have hF := fun i => (hD.legal i).fair
  -- with the place `z`
  have at_z : ∀ z, Reached L D (∑ i, flatAdd (D i) + (foundWeight D * log (L.F z) + runWeight D * log (1 - L.F z))) := fun z => by
    have ha : Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
    have h0 : ∀ k : ℕ, 0 < 1 / ((k : ℝ) + 1) := fun k => by positivity
    refine reached_of_tends (u := atTop) (a := fun k : ℕ => 1 / ((k : ℝ) + 1)) (b := fun _ => z) (.of_forall h0)
      (fun a0 A R ha0 => (ha.eventually (gt_mem_nhds ha0)).mono fun k hk h => absurd h.1 (not_le.mpr hk)) ?_
    rw [← sum_openAdd, ← Finset.sum_add_distrib]
    refine tendsto_finsetSum _ fun i _ => flat_row (.of_forall h0) ha tendsto_const_nhds (hF i) (hD.speaks i) ?_
    by_contra hc
    push Not at hc
    obtain ⟨h1, h2, h3⟩ := hc
    have hl := hF i
    have hne : (D i).starts ≠ ⊤ ∧ (D i).stops ≠ ⊥ := by
      cases es : (D i).seen with
      | «at» y => simp [LineRow.starts, LineRow.stops, es]
      | within p q =>
        have := hl.range p q es
        simp only [LineRow.starts, LineRow.stops, es]
        exact ⟨(this.trans_le le_top).ne, (bot_le.trans_lt this).ne'⟩
    obtain ⟨k1, k2⟩ := hA i (D i).starts.toReal (D i).stops.toReal (EReal.coe_toReal hne.1 h1).symm (EReal.coe_toReal h2 hne.2).symm
    exact k2 (h3 k1)
  -- the best place
  intro a0 A R y ha0 hy
  suffices h : ∃ z, y < ∑ i, flatAdd (D i) + (foundWeight D * log (L.F z) + runWeight D * log (1 - L.F z)) by
    obtain ⟨z, hz⟩ := h; exact at_z z a0 A R y ha0 hz
  obtain ⟨w1, w2⟩ := weights_nonneg hF
  have near : ∀ {g : ℝ → ℝ} {u : Filter ℝ} [u.NeBot], Tendsto g u (𝓝 (split (foundWeight D) (runWeight D))) → ∃ z, y < ∑ i, flatAdd (D i) + g z := fun h =>
    (((tendsto_const_nhds (x := ∑ i, flatAdd (D i))).add h).eventually (lt_mem_nhds (show y < _ from hy))).exists
  rcases w1.eq_or_lt with e1 | w1
  · refine near (u := atBot) ?_
    rw [← e1, split_zero']
    simpa using ((L.low.const_sub 1).log (by norm_num)).const_mul (runWeight D)
  rcases w2.eq_or_lt with e2 | w2
  · refine near (u := atTop) ?_
    rw [← e2, split_zero]
    simpa using (L.high.log one_ne_zero).const_mul (foundWeight D)
  · obtain ⟨z, hz⟩ : ∃ z, L.F z = foundWeight D / (foundWeight D + runWeight D) := by
      have h1 : 0 < foundWeight D / (foundWeight D + runWeight D) := by positivity
      have h2 : foundWeight D / (foundWeight D + runWeight D) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
      obtain ⟨x, hx⟩ := (L.low.eventually (gt_mem_nhds h1)).exists
      obtain ⟨y, hy⟩ := (L.high.eventually (lt_mem_nhds h2)).exists
      exact mem_range_of_exists_le_of_exists_ge L.cont_F ⟨x, hx.le⟩ ⟨y, hy.le⟩
    refine ⟨z, ?_⟩
    have e : 1 - foundWeight D / (foundWeight D + runWeight D) = runWeight D / (foundWeight D + runWeight D) := by
      have : foundWeight D + runWeight D ≠ 0 := by positivity
      field_simp; ring
    rw [hz, e]; exact hy

/-- A failure with no start at all, in a window without one. -/
lemma add_both_starts {α : Type*} {u : Filter α} {a b : α → ℝ} {H : ℝ} (hf : Far L u a b H) {row : LineRow} (h : Fair row) (hl : row.l = ⊥) (hs : row.starts = ⊥) :
    Tendsto (fun k => L.add (a k) (b k) row) u (𝓝 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  cases seen with
  | «at» y => simp [LineRow.starts] at hs
  | within p q =>
    obtain rfl : p = ⊥ := hs
    have h1 := upTo_one hf (h.range ⊥ q rfl).ne'
    have h2 := upTo_one hf (show r ≠ ⊥ from h.window.ne')
    simpa [Law.add, Law.seen, Law.chance] using ((h1.log one_ne_zero).sub (h2.log one_ne_zero)).const_mul n

/-- `X_+ (H)`, for rows of which a failure can be at the start of its window. -/
lemma fall_tends (hT : Tame L) (hS : Steady L) (hF : ∀ i, Fair (D i)) (hA : FallAllowed D) {H : ℝ} (hH : 0 < H) :
    ∃ a b : ℕ → ℝ, (∀ᶠ k in atTop, 0 < a k) ∧ Tendsto b atTop atTop ∧ Tendsto (fun k => L.lik D (a k) (b k)) atTop (𝓝 (fallValue D H)) := by
  obtain ⟨a, b, hb, hf⟩ := hS.exists_far hT hH
  refine ⟨a, b, hf.pos, hb, tendsto_finsetSum _ fun i _ => ?_⟩
  by_cases hl : (D i).l = ⊥
  · rw [fallAdd, if_pos hl]; exact add_both_starts hf (hF i) hl (hA i hl)
  · exact add_tends_fall hT hf hH (hF i) hl

lemma fall_reached (hU : Usual L) (hF : ∀ i, Fair (D i)) (hA : FallAllowed D) {H : ℝ} (hH : 0 < H) : Reached L D (fallValue D H) := by
  obtain ⟨a, b, h0, hb, h⟩ := fall_tends hU.tame hU.right hF hA hH
  exact reached_of_tends h0 (fun a0 A R _ => (hb.eventually_gt_atTop R).mono fun k hk h => absurd (h.2.2) (not_le.mpr (hk.trans_le (le_abs_self _)))) h

/-- `X_- (H)`. -/
lemma rise_reached (hU : Usual L) (hF : ∀ i, Fair (D i)) (hA : FallAllowed (mirror D)) {H : ℝ} (hH : 0 < H) : Reached L D (fallValue (mirror D) H) := by
  obtain ⟨a, b, h0, hb, h⟩ := fall_tends hU.tame.flip hU.left (fun i => (hF i).flip) hA hH
  refine reached_of_tends (b := fun k => -b k) h0 (fun a0 A R _ => (hb.eventually_gt_atTop R).mono fun k hk h => ?_) (h.congr fun k => ?_)
  · have := h.2.2; rw [abs_neg] at this; exact absurd this (not_le.mpr (hk.trans_le (le_abs_self _)))
  · have := lik_mirror (L := L) (D := D) (a k) (-b k)
    rw [neg_neg] at this; exact this

/-- **`B` is reached**: outside any closed box of the half-plane there are members as near to it as one likes. -/
theorem limits_reached (hU : Usual L) (hD : Data D) {y : ℝ} (hy : (y : EReal) < limitTop D) (a0 A R : ℝ) (h0 : 0 < a0) :
    ∃ a b, 0 < a ∧ ¬ InBox a0 A R a b ∧ y < L.lik D a b := by
  have hF := fun i => (hD.legal i).fair
  obtain ⟨x, hx, hyx⟩ := lt_sSup_iff.mp hy
  rcases hx with (⟨c, hc, rfl⟩ | ⟨hA, rfl⟩) | (⟨hA, H, hH, rfl⟩ | ⟨hA, H, hH, rfl⟩) <;> have hyx := EReal.coe_lt_coe_iff.mp hyx
  · exact touch_reached hU.tame.steep hD hc a0 A R y h0 hyx
  · exact flat_reached hD hA a0 A R y h0 hyx
  · exact fall_reached hU hF hA hH a0 A R y h0 hyx
  · exact rise_reached hU hF hA hH a0 A R y h0 hyx

/-! ## Theorem 1 -/

/-- The members leave every closed and bounded set of the half-plane. -/
def Leaves (a b : ℕ → ℝ) : Prop := ∀ K : Set (ℝ × ℝ), IsCompact K → K ⊆ {p | 0 < p.1} → ∀ᶠ k in atTop, (a k, b k) ∉ K

lemma Leaves.out {a b : ℕ → ℝ} (h : Leaves a b) {a0 : ℝ} (ha : 0 < a0) (A R : ℝ) : ∀ᶠ k in atTop, ¬ InBox a0 A R (a k) (b k) := by
  refine (h (Icc a0 A ×ˢ Icc (-R) R) (isCompact_Icc.prod isCompact_Icc) fun p hp => ha.trans_le hp.1.1).mono fun k hk hb => hk ⟨⟨hb.1, hb.2.1⟩, abs_le.mp hb.2.2⟩

/-- Members outside a growing box leave every closed and bounded set. -/
lemma leaves_of_out {a b : ℕ → ℝ} (h : ∀ k : ℕ, ¬ InBox (1 / (k + 1)) (k + 1) (k + 1) (a k) (b k)) : Leaves a b := fun K hK hpos => by
  rcases K.eq_empty_or_nonempty with rfl | hne
  · exact .of_forall fun k => notMem_empty _
  obtain ⟨p0, hp0, hmin⟩ := hK.exists_isMinOn hne continuous_fst.continuousOn
  obtain ⟨p1, -, hmax⟩ := hK.exists_isMaxOn hne continuous_fst.continuousOn
  obtain ⟨p2, -, hmaxb⟩ := hK.exists_isMaxOn hne continuous_snd.abs.continuousOn
  have h0 : 0 < p0.1 := hpos hp0
  filter_upwards [tendsto_natCast_atTop_atTop.eventually_ge_atTop (max (1 / p0.1) (max p1.1 |p2.2|))] with k hk hmem
  refine h k ⟨?_, ?_, ?_⟩
  · have h1 := isMinOn_iff.mp hmin _ hmem
    have h2 : 1 / p0.1 ≤ k + 1 := (le_max_left _ _).trans (hk.trans (by linarith))
    have h3 := one_div_le_one_div_of_le (by positivity) h2
    rw [one_div_one_div] at h3; exact h3.trans h1
  · have h1 := isMaxOn_iff.mp hmax _ hmem
    have h2 := (le_max_left p1.1 |p2.2|).trans ((le_max_right _ _).trans hk)
    simp only at h1; linarith
  · have h1 := isMaxOn_iff.mp hmaxb _ hmem
    have h2 := (le_max_right p1.1 |p2.2|).trans ((le_max_right _ _).trans hk)
    simp only at h1; linarith

/-- For any law with what the page asks. -/
theorem ways_out_of_law (hU : Usual L) (hO : SteepFalls L D) (hD : Data D) (hN : NoTime D) :
    (∀ a b : ℕ → ℝ, (∀ k, 0 < a k) → Leaves a b → limsup (fun k => (L.lik D (a k) (b k) : EReal)) atTop ≤ limitTop D) ∧
      ∃ a b : ℕ → ℝ, (∀ k, 0 < a k) ∧ Leaves a b ∧ Tendsto (fun k => (L.lik D (a k) (b k) : EReal)) atTop (𝓝 (limitTop D)) := by
  have up : ∀ a b : ℕ → ℝ, (∀ k, 0 < a k) → Leaves a b → ∀ x : EReal, limitTop D < x → ∀ᶠ k in atTop, (L.lik D (a k) (b k) : EReal) < x := fun a b h0 hl x hx => by
    obtain ⟨M, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hx
    obtain ⟨a0, A, R, ha0, hbox⟩ := below_limits hU hO hD hN h1
    filter_upwards [hl.out ha0 A R] with k hk
    exact (EReal.coe_lt_coe_iff.mpr (not_le.mp fun h => hk (hbox _ _ (h0 k) h))).trans h2
  refine ⟨fun a b h0 hl => le_of_forall_gt_imp_ge_of_dense fun x hx => limsup_le_of_le (by isBoundedDefault) ((up a b h0 hl x hx).mono fun k h => h.le), ?_⟩
  rcases eq_or_ne (limitTop D) ⊥ with hB | hB
  · -- any members will do
    have h0 : ∀ k : ℕ, 0 < 1 / ((k : ℝ) + 2) := fun k => by positivity
    have hl : Leaves (fun k : ℕ => 1 / ((k : ℝ) + 2)) fun _ => 0 := leaves_of_out fun k h => absurd h.1 (not_le.mpr (one_div_lt_one_div_of_lt (by positivity) (by linarith)))
    refine ⟨_, _, h0, hl, tendsto_order.mpr ⟨fun x hx => ?_, up _ _ h0 hl⟩⟩
    rw [hB] at hx; exact absurd hx not_lt_bot
  · obtain ⟨x, -, hx, hlim⟩ := exists_seq_strictMono_tendsto' (bot_lt_iff_ne_bot.mpr hB)
    have ex : ∀ k : ℕ, ∃ a b, 0 < a ∧ ¬ InBox (1 / (k + 1)) (k + 1) (k + 1) a b ∧ x k < (L.lik D a b : EReal) := fun k => by
      obtain ⟨y, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (hx k).2
      obtain ⟨a, b, h3, h4, h5⟩ := limits_reached hU hD h2 (1 / (k + 1)) (k + 1) (k + 1) (by positivity)
      exact ⟨a, b, h3, h4, h1.trans (EReal.coe_lt_coe_iff.mpr h5)⟩
    choose a b h0 hout hlik using ex
    have hl := leaves_of_out hout
    refine ⟨a, b, h0, hl, tendsto_order.mpr ⟨fun y hy => ?_, up a b h0 hl⟩⟩
    exact (hlim.eventually (lt_mem_nhds hy)).mono fun k hk => hk.trans (hlik k)

/-- **Theorem 1** of truncated.rst. With no single time that explains every row, but for one that is touched from both sides without a failure at a
known time: along members that leave every closed and bounded set the log-likelihood ends no higher than the highest of the four
limits, and there are such members along which it tends to that. For a GumbelLEV no failure is at the end of its own window. -/
theorem ways_out (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) :
    (∀ a b : ℕ → ℝ, (∀ k, 0 < a k) → Leaves a b → limsup (fun k => (F.law.lik D (a k) (b k) : EReal)) atTop ≤ limitTop D) ∧
      ∃ a b : ℕ → ℝ, (∀ k, 0 < a k) ∧ Leaves a b ∧ Tendsto (fun k => (F.law.lik D (a k) (b k) : EReal)) atTop (𝓝 (limitTop D)) :=
  ways_out_of_law F.usual (hF.ends.steepFalls F.tame hD) hD hN

/-! ## Theorem 2 -/

theorem best_iff_limits_of_law (hU : Usual L) (hO : SteepFalls L D) (hD : Data D) (hN : NoTime D) :
    L.HasBest D ↔ ∃ a b, 0 < a ∧ limitTop D ≤ (L.lik D a b : EReal) := by
  constructor
  · rintro ⟨a, b, ha, hb⟩
    refine ⟨a, b, ha, not_lt.mp fun h => ?_⟩
    obtain ⟨a', b', ha', -, h'⟩ := limits_reached hU hD h 1 1 1 one_pos
    exact absurd (hb a' b' ha') (not_le.mpr h')
  · rintro ⟨a, b, ha, hb⟩
    by_cases hc : ∃ a' b', 0 < a' ∧ limitTop D < (L.lik D a' b' : EReal)
    · obtain ⟨a1, b1, ha1, h1⟩ := hc
      obtain ⟨a0, A, R, ha0, hbox⟩ := below_limits hU hO hD hN h1
      have m1 := hbox a1 b1 ha1 le_rfl
      have hK : IsCompact (Icc a0 A ×ˢ Icc (-R) R) := isCompact_Icc.prod isCompact_Icc
      obtain ⟨⟨x, y⟩, hxy, hmax⟩ := hK.exists_isMaxOn ⟨(a1, b1), ⟨m1.1, m1.2.1⟩, abs_le.mp m1.2.2⟩
        ((continuousOn_lik L hD.legal).mono fun p hp => ha0.trans_le hp.1.1)
      have top := isMaxOn_iff.mp hmax
      refine ⟨x, y, ha0.trans_le hxy.1.1, fun a' b' ha' => ?_⟩
      by_cases hl : L.lik D a1 b1 ≤ L.lik D a' b'
      · have m := hbox a' b' ha' hl
        exact top (a', b') ⟨⟨m.1, m.2.1⟩, abs_le.mp m.2.2⟩
      · exact (not_le.mp hl).le.trans (top (a1, b1) ⟨⟨m1.1, m1.2.1⟩, abs_le.mp m1.2.2⟩)
    · push Not at hc
      exact ⟨a, b, ha, fun a' b' ha' => EReal.coe_le_coe_iff.mp ((hc a' b' ha').trans hb)⟩

/-- **Theorem 2** of truncated.rst. There is a highest point exactly if some member is as high as the highest of the four limits. -/
theorem best_iff_limits (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) :
    F.law.HasBest D ↔ ∃ a b, 0 < a ∧ limitTop D ≤ (F.law.lik D a b : EReal) := best_iff_limits_of_law F.usual (hF.ends.steepFalls F.tame hD) hD hN

/-- **Theorem 2**, its last sentence: with all four limits ruled out there is a highest point. -/
theorem best_of_no_limit (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) (hB : limitTop D = ⊥) : F.law.HasBest D :=
  (best_iff_limits F hF hD hN).mpr ⟨1, 0, one_pos, hB ▸ bot_le⟩

/-- The four things of Theorem 5 rule out all four limits. -/
theorem four_things_no_limit (h4 : FourThings D) : limitTop D = ⊥ := by
  refine sSup_eq_bot.mpr fun x hx => absurd hx ?_
  rintro ((⟨c, hc, -⟩ | ⟨hA, -⟩) | (⟨hA, -⟩ | ⟨hA, -⟩))
  · have := h4.apart; rw [hc.1, hc.2.1] at this; exact lt_irrefl _ this
  · obtain ⟨i, p, q, h1, h2, h3⟩ := h4.between
    obtain ⟨k1, k2⟩ := hA i p q h1 h2
    exact h3.elim k1 k2
  · obtain ⟨i, p, h1, h2⟩ := h4.running
    have := hA i h1; rw [h2] at this; exact EReal.coe_ne_bot _ this
  · obtain ⟨i, q, h1, h2⟩ := h4.failed
    have := hA i (by simp [mirror, LineRow.flip, h1])
    rw [mirror, flip_starts, h2, ← EReal.coe_neg] at this; exact EReal.coe_ne_bot _ this

/-! ## The integral of the page -/

/-- `fallChance` is the integral of `exp (-H y)` over the range, for a start that is finite. -/
theorem fallChance_eq {H : ℝ} (hH : 0 < H) {p : ℝ} {q : EReal} (h : (p : EReal) ≤ q) : fallChance H p q = ∫ y in {y : ℝ | p < y ∧ (y : EReal) ≤ q}, exp (-(H * y)) := by
  have d : ∀ x, HasDerivAt (fun x => -exp (-(H * x)) / H) (exp (-(H * x))) x := fun x => by
    have := (((hasDerivAt_id x).const_mul H).neg.exp).neg.div_const H
    refine this.congr_deriv ?_
    simp only [Pi.neg_apply, id]; field_simp
  induction q with
  | bot => exact absurd h (by simp)
  | top =>
    have e : {y : ℝ | p < y ∧ (y : EReal) ≤ ⊤} = Ioi p := by ext y; simp
    have hlim : Tendsto (fun x => -exp (-(H * x)) / H) atTop (𝓝 (-0 / H)) :=
      ((tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hH)).neg).div_const H
    rw [e, MeasureTheory.integral_Ioi_of_hasDerivAt_of_nonneg' (fun x _ => d x) (fun x _ => (exp_pos _).le) hlim]
    simp only [fallChance, fade_coe, fade_top]; ring
  | coe q =>
    have hpq := EReal.coe_le_coe_iff.mp h
    have e : {y : ℝ | p < y ∧ (y : EReal) ≤ q} = Ioc p q := by ext y; simp
    rw [e, ← intervalIntegral.integral_of_le hpq, intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => d x) (Continuous.intervalIntegrable (by fun_prop) _ _)]
    simp only [fallChance, fade_coe]; ring

end Surpyval.TruncatedLimitsReached

#print axioms Surpyval.TruncatedLimitsReached.ways_out
#print axioms Surpyval.TruncatedLimitsReached.best_iff_limits
#print axioms Surpyval.TruncatedLimitsReached.best_of_no_limit
