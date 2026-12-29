import SurpyvalProofs.TruncatedLimitsRight

/-!
# No way out ends higher than a limit

The first half of the proof of Theorem 1 of `docs/proofs/truncated.rst`, case by case. Members on which the log-likelihood
stays at least `M` are on their way

* with the top far below every age (`far_ceiling`; the mirror image is `far_ceiling_left`),
* flat with a place that stays (`truncated_flat_ceiling`),
* gathering at the one time that is touched from both sides (`gather_ceiling`).

Then `M` is at most a limit that is not ruled out.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLimitsCeiling

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedLosses TruncatedEnough TruncatedTouch TruncatedLimits TruncatedLimitsRight

variable {L : Law} {ι : Type*} [Fintype ι] {D : ι → LineRow} {α : Type*} {u : Filter α} {a b : α → ℝ}

/-! ## Sums -/

/-- What is under `G` in the end, or as near to it as one likes. -/
def Under (u : Filter α) (g : α → ℝ) (G : ℝ) : Prop := ∀ e, 0 < e → ∀ᶠ k in u, g k ≤ G + e

lemma _root_.Filter.Tendsto.under {g : α → ℝ} {G : ℝ} (h : Tendsto g u (𝓝 G)) : Under u g G := fun e he =>
  (h.eventually (gt_mem_nhds (lt_add_of_pos_right G he))).mono fun _ h => h.le

lemma _root_.Filter.Tendsto.under_bot {g : α → ℝ} (h : Tendsto g u atBot) (G : ℝ) : Under u g G := fun e _ => h.eventually_le_atBot _

lemma under_le {g : α → ℝ} {G : ℝ} (h : ∀ᶠ k in u, g k ≤ G) : Under u g G := fun e he => h.mono fun _ h => h.trans (by linarith)

lemma sum_under [u.NeBot] {g : ι → α → ℝ} {G : ι → ℝ} (h : ∀ i, Under u (g i) (G i)) {M : ℝ} (hM : ∀ᶠ k in u, M ≤ ∑ i, g i k) : M ≤ ∑ i, G i := by
  refine le_of_forall_pos_le_add fun e he => ?_
  have hc : (0 : ℝ) < Fintype.card ι + 1 := by positivity
  have h1 : ∀ᶠ k in u, ∀ i, g i k ≤ G i + e / (Fintype.card ι + 1) := eventually_all.mpr fun i => h i _ (by positivity)
  obtain ⟨k, h2, h3⟩ := (hM.and h1).exists
  have h4 : ∑ i, g i k ≤ ∑ i, (G i + e / (Fintype.card ι + 1)) := Finset.sum_le_sum fun i _ => h3 i
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h4
  have h5 : (Fintype.card ι : ℝ) * (e / (Fintype.card ι + 1)) ≤ e := by
    rw [mul_div_assoc', div_le_iff₀ hc]; nlinarith
  linarith

/-- No row can add minus infinity. -/
lemma none_lost [u.NeBot] {g : ι → α → ℝ} {G : ι → ℝ} (h : ∀ i, Under u (g i) (G i)) {M : ℝ} (hM : ∀ᶠ k in u, M ≤ ∑ i, g i k) (j : ι)
    (hj : Tendsto (g j) u atBot) : False := by
  classical
  have := sum_under (G := fun i => if i = j then M - 1 - ∑ i ∈ Finset.univ.erase j, G i else G i) (fun i => by
    by_cases e : i = j
    · subst e; exact hj.under_bot _
    · simp only [if_neg e]; exact h i) hM
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), if_pos rfl, Finset.sum_congr rfl fun i hi => if_neg (Finset.ne_of_mem_erase hi)] at this
  linarith

/-! ## The top far below every age -/

lemma known_starts {row : LineRow} (h : row.starts = ⊥) : ∀ y, row.seen ≠ .at y := fun y e => by simp [LineRow.starts, e] at h

lemma known_stops {row : LineRow} (h : row.stops = ⊤) : ∀ y, row.seen ≠ .at y := fun y e => by simp [LineRow.stops, e] at h

lemma split_zero (w : ℝ) : split w 0 = 0 := by
  rcases eq_or_ne w 0 with rfl | h
  · simp [split]
  · simp [split, div_self h]

lemma split_zero' (w : ℝ) : split 0 w = 0 := by
  rcases eq_or_ne w 0 with rfl | h
  · simp [split]
  · simp [split, div_self h]

/-- **Case 2 of the proof.** -/
theorem far_ceiling [u.NeBot] (hT : Tame L) (hF : ∀ i, Fair (D i)) (hS : ∀ i, (D i).Says) {H : ℝ} (hH : 0 ≤ H) (hf : Far L u a b H) {M : ℝ}
    (hM : ∀ᶠ k in u, M ≤ L.lik D (a k) (b k)) : (0 < H ∧ FallAllowed D ∧ M ≤ fallValue D H) ∨ (FlatAllowed D ∧ M ≤ flatValue D) := by
  have low : ∀ i, (D i).l = ⊥ → Under u (fun k => L.add (a k) (b k) (D i)) 0 := fun i hl => by
    by_cases hs : (D i).starts = ⊥
    · exact under_le (hf.pos.mono fun k hk => add_le_zero (hF i) (known_starts hs) hk _)
    · exact (add_no_start hf (hF i) hl hs).under_bot 0
  rcases hH.eq_or_lt with rfl | hH
  · right
    have hu : ∀ i, Under u (fun k => L.add (a k) (b k) (D i)) (flatAdd (D i)) := fun i => by
      by_cases hl : (D i).l = ⊥
      · rw [flatAdd, if_pos (.inl hl)]; exact low i hl
      by_cases hr : (D i).r = ⊤
      · rw [flatAdd, if_pos (.inr hr)]
        by_cases hs : (D i).stops = ⊤
        · exact under_le (hf.pos.mono fun k hk => add_le_zero (hF i) (known_stops hs) hk _)
        · exact (add_no_end hT hf (hF i) hl hr hs).under_bot 0
      · exact (add_tends_flat (hf.even_zero hT) hf.pos (hF i) hl hr).under
    have starts : ∀ i, (D i).l = ⊥ → (D i).starts = ⊥ := fun i hl => by_contra fun hs => none_lost hu hM i (add_no_start hf (hF i) hl hs)
    refine ⟨fun i p q hp hq => ⟨fun hl => ?_, fun hr => ?_⟩, ?_⟩
    · have := starts i hl; rw [hp] at this; exact EReal.coe_ne_bot _ this
    · by_cases hl : (D i).l = ⊥
      · have := starts i hl; rw [hp] at this; exact EReal.coe_ne_bot _ this
      · exact none_lost hu hM i (add_no_end hT hf (hF i) hl hr (by rw [hq]; exact EReal.coe_ne_top _))
    · have h1 := sum_under hu hM
      have h2 : runWeight D = 0 := by
        classical
        refine Finset.sum_eq_zero fun i _ => if_neg fun ⟨hl, hr, hs⟩ => ?_
        have h3 := starts i hl
        have h4 := hS i
        revert hl hr hs h3 h4
        obtain ⟨seen, l, r, n⟩ := D i
        cases seen with
        | «at» y => intro _ _ hs; simp [LineRow.stops] at hs
        | within p q =>
          intro hl hr hs h3 h4
          simp only [LineRow.stops, LineRow.starts, LineRow.Says] at hl hr hs h3 h4
          simp [hl, hr, hs, h3] at h4
      rw [flatValue, h2, split_zero, add_zero]; exact h1
  · left
    have hu : ∀ i, Under u (fun k => L.add (a k) (b k) (D i)) (fallAdd H (D i)) := fun i => by
      by_cases hl : (D i).l = ⊥
      · rw [fallAdd, if_pos hl]; exact low i hl
      · exact (add_tends_fall hT hf hH (hF i) hl).under
    exact ⟨hH, fun i hl => by_contra fun hs => none_lost hu hM i (add_no_start hf (hF i) hl hs), sum_under hu hM⟩

/-! ## Its mirror image -/

lemma lik_mirror (x y : ℝ) : L.flip.lik (mirror D) x (-y) = L.lik D x y := Finset.sum_congr rfl fun i _ => add_flip x y (D i)

lemma says_flip {row : LineRow} (h : row.Says) : row.flip.Says := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => trivial
  | within p q => rcases h with h | h
                  · exact .inr (EReal.neg_lt_neg_iff.mpr h)
                  · exact .inl (EReal.neg_lt_neg_iff.mpr h)

lemma toReal_neg' (e : EReal) : (-e).toReal = -e.toReal := by
  induction e with
  | bot => simp
  | top => simp
  | coe x => rw [← EReal.coe_neg, EReal.toReal_coe, EReal.toReal_coe]

lemma flatAdd_flip (row : LineRow) : flatAdd row.flip = flatAdd row := by
  obtain ⟨seen, l, r, n⟩ := row
  have e : ((LineRow.mk seen l r n).flip.l = ⊥ ∨ (LineRow.mk seen l r n).flip.r = ⊤) ↔ (l = ⊥ ∨ r = ⊤) := by
    simp only [LineRow.flip, EReal.neg_eq_bot_iff, EReal.neg_eq_top_iff]; exact or_comm
  unfold flatAdd
  simp only [e]
  cases seen with
  | «at» y => simp only [LineRow.flip, flatLen, toReal_neg']; congr 4; ring
  | within p q => simp only [LineRow.flip, flatLen, toReal_neg']; congr 4 <;> ring

lemma split_comm (v w : ℝ) : split v w = split w v := by unfold split; rw [add_comm v w]; ring

lemma flatValue_mirror : flatValue (mirror D) = flatValue D := by
  have h1 : foundWeight (mirror D) = runWeight D := by
    classical
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [mirror, flip_starts]
    simp only [LineRow.flip, EReal.neg_eq_bot_iff, EReal.neg_eq_top_iff]
    congr 1; exact propext ⟨fun ⟨h1, h2, h3⟩ => ⟨h2, h1, h3⟩, fun ⟨h1, h2, h3⟩ => ⟨h2, h1, h3⟩⟩
  have h2 : runWeight (mirror D) = foundWeight D := by
    classical
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [mirror, flip_stops]
    simp only [LineRow.flip, EReal.neg_eq_bot_iff, EReal.neg_eq_top_iff]
    congr 1; exact propext ⟨fun ⟨h1, h2, h3⟩ => ⟨h2, h1, h3⟩, fun ⟨h1, h2, h3⟩ => ⟨h2, h1, h3⟩⟩
  rw [flatValue, flatValue, h1, h2, split_comm]
  congr 1; exact Finset.sum_congr rfl fun i _ => flatAdd_flip (D i)

omit [Fintype ι] in
lemma flatAllowed_of_mirror (h : FlatAllowed (mirror D)) : FlatAllowed D := fun i p q hp hq => by
  obtain ⟨h1, h2⟩ := h i (-q) (-p) (by rw [mirror, flip_starts, hq, EReal.coe_neg]) (by rw [mirror, flip_stops, hp, EReal.coe_neg])
  simp only [mirror, LineRow.flip, ne_eq, EReal.neg_eq_bot_iff, EReal.neg_eq_top_iff] at h1 h2
  exact ⟨h2, h1⟩

/-- **Case 3.** -/
theorem far_ceiling_left [u.NeBot] (hT : Tame L) (hF : ∀ i, Fair (D i)) (hS : ∀ i, (D i).Says) {H : ℝ} (hH : 0 ≤ H) (hf : Far L.flip u a (fun k => -b k) H) {M : ℝ}
    (hM : ∀ᶠ k in u, M ≤ L.lik D (a k) (b k)) : (0 < H ∧ FallAllowed (mirror D) ∧ M ≤ fallValue (mirror D) H) ∨ (FlatAllowed D ∧ M ≤ flatValue D) := by
  rcases far_ceiling (D := mirror D) hT.flip (fun i => (hF i).flip) (fun i => says_flip (hS i)) hH hf (hM.mono fun k hk => by rwa [lik_mirror]) with h | ⟨h1, h2⟩
  · exact .inl h
  · exact .inr ⟨flatAllowed_of_mirror h1, by rwa [flatValue_mirror] at h2⟩

/-! ## Flat -/

/-- What a chance tends to. -/
noncomputable def flatUpTo (L : Law) (z : ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (_ : ℝ) => L.F z

@[simp] lemma flatUpTo_bot (z : ℝ) : flatUpTo L z ⊥ = 0 := rfl
@[simp] lemma flatUpTo_top (z : ℝ) : flatUpTo L z ⊤ = 1 := rfl
@[simp] lemma flatUpTo_coe (z x : ℝ) : flatUpTo L z (x : EReal) = L.F z := rfl

lemma flat_upTo {z : ℝ} (ha : Tendsto a u (𝓝 0)) (hb : Tendsto b u (𝓝 z)) (e : EReal) : Tendsto (fun k => L.upTo (a k) (b k) e) u (𝓝 (flatUpTo L z e)) := by
  induction e with
  | bot => exact tendsto_const_nhds
  | top => exact tendsto_const_nhds
  | coe x =>
    have := (ha.mul_const x).add hb
    rw [zero_mul, zero_add] at this
    exact (L.cont_F.tendsto z).comp this

lemma flat_even {z : ℝ} (h0 : ∀ᶠ k in u, 0 < a k) (ha : Tendsto a u (𝓝 0)) (hb : Tendsto b u (𝓝 z)) : Even L u a b := fun p q x hx => by
  have near : ∀ x : α → ℝ, (∀ k, x k ∈ Icc p q) → Tendsto (fun k => L.f (a k * x k + b k)) u (𝓝 (L.f z)) := fun x hx => by
    have h1 : Tendsto (fun k => a k * x k) u (𝓝 0) := by
      refine squeeze_zero_norm' (a := fun k => |a k| * (|p| + |q|)) (.of_forall fun k => ?_) (by simpa using ha.abs.mul_const (|p| + |q|))
      rw [norm_mul, norm_eq_abs, norm_eq_abs]
      gcongr
      obtain ⟨h1, h2⟩ := hx k
      exact abs_le.mpr ⟨by linarith [neg_abs_le p, abs_nonneg q], by linarith [le_abs_self q, abs_nonneg p]⟩
    have := h1.add hb
    rw [zero_add] at this
    exact (L.cont.tendsto z).comp this
  rcases u.eq_or_neBot with rfl | hu
  · exact tendsto_bot
  have hpq := (hx hu.nonempty.some).1.trans (hx hu.nonempty.some).2
  have := (near x hx).div (near (fun _ => p) fun k => ⟨le_rfl, hpq⟩) (L.pos z).ne'
  rw [div_self (L.pos z).ne'] at this
  refine this.congr' ?_
  filter_upwards [h0] with k hk
  simp only [Pi.div_apply, Law.dens]; field_simp

/-- A row with two finite ends in a window with an open end adds minus infinity. -/
lemma flat_lost {z : ℝ} (h0 : ∀ᶠ k in u, 0 < a k) (ha : Tendsto a u (𝓝 0)) (hb : Tendsto b u (𝓝 z)) {row : LineRow} (h : Fair row) (hw : row.l = ⊥ ∨ row.r = ⊤)
    (h1 : row.starts ≠ ⊥) (h2 : row.stops ≠ ⊤) : Tendsto (fun k => L.add (a k) (b k) row) u atBot := by
  refine add_atBot h h0 ?_
  have w0 : 0 < flatUpTo L z row.r - flatUpTo L z row.l := by
    have hw' := h.window
    have p1 := L.F_pos z
    have p2 := L.F_lt_one z
    revert hw hw'
    generalize row.l = l; generalize row.r = r
    intro hw hw'
    induction l with
    | bot => induction r with
      | bot => exact absurd hw' (lt_irrefl _)
      | top => simp
      | coe r => simpa using p1
    | top => exact absurd hw' not_top_lt
    | coe l =>
      obtain rfl : r = ⊤ := hw.resolve_left (EReal.coe_ne_bot _)
      simpa using p2
  have w : Tendsto (fun k => L.chance (a k) (b k) row.l row.r) u (𝓝 (flatUpTo L z row.r - flatUpTo L z row.l)) := (flat_upTo ha hb _).sub (flat_upTo ha hb _)
  have s : Tendsto (fun k => L.seen (a k) (b k) row.seen) u (𝓝 0) := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y =>
      have := (ha.mul_const y).add hb
      rw [zero_mul, zero_add] at this
      simpa [Law.seen, Law.dens] using ha.mul ((L.cont.tendsto z).comp this)
    | within p q =>
      have hpq := h.range p q rfl
      simp only [LineRow.starts, LineRow.stops] at h1 h2
      have := (flat_upTo (L := L) ha hb q).sub (flat_upTo (L := L) ha hb p)
      induction p with
      | bot => exact absurd rfl h1
      | top => exact absurd hpq not_top_lt
      | coe p => induction q with
        | bot => exact absurd hpq not_lt_bot
        | top => exact absurd rfl h2
        | coe q => rw [flatUpTo_coe, flatUpTo_coe, sub_self] at this; exact this
  simpa [Pi.div_def] using s.div w w0.ne'

/-- The best split, also where one of the two weights is 0. -/
lemma split_best_zero {v w x : ℝ} (hv : 0 ≤ v) (hw : 0 ≤ w) (h0 : 0 < x) (h1 : x < 1) : v * log x + w * log (1 - x) ≤ split v w := by
  have l1 := log_nonpos h0.le h1.le
  have l2 := log_nonpos (show 0 ≤ 1 - x by linarith) (by linarith)
  rcases hv.eq_or_lt with rfl | hv
  · rw [split_zero', zero_mul, zero_add]; exact mul_nonpos_of_nonneg_of_nonpos hw l2
  rcases hw.eq_or_lt with rfl | hw
  · rw [split_zero, zero_mul, add_zero]; exact mul_nonpos_of_nonneg_of_nonpos hv.le l1
  exact (split_best hv hw h0 h1).1

open Classical in
/-- What a unit without a window adds in the end. -/
noncomputable def openAdd (L : Law) (z : ℝ) (row : LineRow) : ℝ :=
  (if row.l = ⊥ ∧ row.r = ⊤ ∧ row.starts = ⊥ then row.n else 0) * log (L.F z) + (if row.l = ⊥ ∧ row.r = ⊤ ∧ row.stops = ⊤ then row.n else 0) * log (1 - L.F z)

lemma sum_openAdd (z : ℝ) : ∑ i, openAdd L z (D i) = foundWeight D * log (L.F z) + runWeight D * log (1 - L.F z) := by
  simp only [openAdd, Finset.sum_add_distrib, ← Finset.sum_mul, foundWeight, runWeight]

lemma weights_nonneg (hF : ∀ i, Fair (D i)) : 0 ≤ foundWeight D ∧ 0 ≤ runWeight D := by
  classical
  constructor <;> exact Finset.sum_nonneg fun i _ => by split_ifs; exacts [(hF i).weight.le, le_rfl]

/-- A row that is not lost tends to what it adds under the flat law. -/
lemma flat_row {z : ℝ} (h0 : ∀ᶠ k in u, 0 < a k) (ha : Tendsto a u (𝓝 0)) (hb : Tendsto b u (𝓝 z)) {row : LineRow} (h : Fair row) (hs : row.Says)
    (hk : row.starts = ⊥ ∨ row.stops = ⊤ ∨ (row.l ≠ ⊥ ∧ row.r ≠ ⊤)) : Tendsto (fun k => L.add (a k) (b k) row) u (𝓝 (flatAdd row + openAdd L z row)) := by
  have p1 := L.F_pos z
  have p2 := sub_pos.mpr (L.F_lt_one z)
  by_cases hw : row.l = ⊥ ∨ row.r = ⊤
  · -- a window with an open end
    have hk' : row.starts = ⊥ ∨ row.stops = ⊤ := by
      rcases hk with h | h | h
      · exact .inl h
      · exact .inr h
      · exact absurd hw (not_or.mpr h)
    rw [flatAdd, if_pos hw, zero_add]
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => simp [LineRow.starts, LineRow.stops] at hk'
    | within p q =>
      have hpq := h.range p q rfl
      have o1 := h.first
      have o3 := h.last
      have t1 := (flat_upTo (L := L) ha hb q).sub (flat_upTo (L := L) ha hb p)
      have t2 := (flat_upTo (L := L) ha hb r).sub (flat_upTo (L := L) ha hb l)
      simp only [LineRow.starts, LineRow.stops, LineRow.Says] at hk' hw hs o1 o3
      have fin : ∀ {s w : ℝ}, 0 < s → 0 < w → flatUpTo L z q - flatUpTo L z p = s → flatUpTo L z r - flatUpTo L z l = w →
          Tendsto (fun k => L.add (a k) (b k) ⟨.within p q, l, r, n⟩) u (𝓝 (n * (log s - log w))) := fun {s w} hs hw e1 e2 => by
        rw [e1] at t1; rw [e2] at t2
        exact ((t1.log hs.ne').sub (t2.log hw.ne')).const_mul n
      unfold openAdd
      simp only [LineRow.starts, LineRow.stops]
      rcases hk' with rfl | rfl
      · obtain rfl : l = ⊥ := le_bot_iff.mp o1
        have hqr : q < r := hs.resolve_left (lt_irrefl _)
        induction q with
        | bot => exact absurd hpq (lt_irrefl _)
        | top => exact absurd hqr not_top_lt
        | coe q => induction r with
          | bot => exact absurd hqr not_lt_bot
          | top => simpa using fin p1 one_pos (by simp) (by simp)
          | coe r => simpa using fin p1 p1 (by simp) (by simp)
      · obtain rfl : r = ⊤ := top_le_iff.mp o3
        have hlp : l < p := hs.resolve_right (lt_irrefl _)
        induction p with
        | bot => exact absurd hlp not_lt_bot
        | top => exact absurd hpq (lt_irrefl _)
        | coe p => induction l with
          | top => exact absurd hlp not_top_lt
          | bot => simpa using fin p2 one_pos (by simp) (by simp)
          | coe l => simpa using fin p2 p2 (by simp) (by simp)
  · have hw' := not_or.mp hw
    have : openAdd L z row = 0 := by simp [openAdd, hw'.1]
    rw [this, add_zero]
    exact add_tends_flat (flat_even h0 ha hb) h0 h hw'.1 hw'.2

/-- **Case 1.** -/
theorem truncated_flat_ceiling [u.NeBot] (hF : ∀ i, Fair (D i)) (hS : ∀ i, (D i).Says) {z : ℝ} (h0 : ∀ᶠ k in u, 0 < a k) (ha : Tendsto a u (𝓝 0)) (hb : Tendsto b u (𝓝 z)) {M : ℝ}
    (hM : ∀ᶠ k in u, M ≤ L.lik D (a k) (b k)) : FlatAllowed D ∧ M ≤ flatValue D := by
  have key : ∀ i, Under u (fun k => L.add (a k) (b k) (D i)) (flatAdd (D i) + openAdd L z (D i)) := fun i => by
    by_cases hk : (D i).starts = ⊥ ∨ (D i).stops = ⊤ ∨ ((D i).l ≠ ⊥ ∧ (D i).r ≠ ⊤)
    · exact (flat_row h0 ha hb (hF i) (hS i) hk).under
    · obtain ⟨k1, k2⟩ := not_or.mp hk
      obtain ⟨k2, k3⟩ := not_or.mp k2
      exact (flat_lost h0 ha hb (hF i) (by tauto) k1 k2).under_bot _
  refine ⟨fun i p q hp hq => ?_, ?_⟩
  · by_contra hc
    exact none_lost key hM i (flat_lost h0 ha hb (hF i) (by tauto) (by rw [hp]; exact EReal.coe_ne_bot _) (by rw [hq]; exact EReal.coe_ne_top _))
  · refine (sum_under key hM).trans ?_
    rw [Finset.sum_add_distrib, sum_openAdd]
    exact add_le_add le_rfl (split_best_zero (weights_nonneg hF).1 (weights_nonneg hF).2 (L.F_pos z) (L.F_lt_one z))

/-! ## Gathering at the time that is touched from both sides -/

/-- **Case 4.** -/
theorem gather_ceiling [u.NeBot] (hD : Data D) {c : ℝ} (hc : Touched D c) (h0 : ∀ᶠ k in u, 0 < a k) (h1 : ∀ x < c, Tendsto (fun k => a k * x + b k) u atBot)
    (h2 : ∀ x > c, Tendsto (fun k => a k * x + b k) u atTop) {M : ℝ} (hM : ∀ᶠ k in u, M ≤ L.lik D (a k) (b k)) : M ≤ split (endWeight D c) (startWeight D c) := by
  classical
  have before : ∀ e : EReal, e < c → Tendsto (fun k => L.upTo (a k) (b k) e) u (𝓝 0) := fun e he => by
    induction e with
    | bot => exact tendsto_const_nhds
    | top => exact absurd he not_top_lt
    | coe x => exact L.low.comp (h1 x (EReal.coe_lt_coe_iff.mp he))
  have after : ∀ e : EReal, (c : EReal) < e → Tendsto (fun k => L.upTo (a k) (b k) e) u (𝓝 1) := fun e he => by
    induction e with
    | bot => exact absurd he not_lt_bot
    | top => exact tendsto_const_nhds
    | coe x => exact L.high.comp (h2 x (EReal.coe_lt_coe_iff.mp he))
  have key : ∀ i, Under u (fun k => L.add (a k) (b k) (D i) - ceiling c (L.F (a k * c + b k)) (D i)) 0 := fun i => by
    have hl := hD.legal i
    have hs : insideStart (D i) ≤ c := hc.1 ▸ le_iSup (fun i => insideStart (D i)) i
    have he : (c : EReal) ≤ insideEnd (D i) := hc.2.1 ▸ iInf_le (fun i => insideEnd (D i)) i
    have hk : ∀ y, (D i).seen ≠ .at y := fun y e => hc.2.2 ⟨i, y, e⟩
    have hn : (D i).EndsAt c → (D i).StartsAt c → False := fun h1 h2 => not_both hl h1 h2 hk
    unfold ceiling
    revert hl hs he hk hn
    obtain ⟨seen, l, r, n⟩ := D i
    intro hl hs he hk hn
    cases seen with
    | «at» y => exact absurd rfl (hk y)
    | within p q =>
      obtain ⟨n0, g1, g2, g3⟩ := hl
      -- the window has all of the law in the end
      have win : l < c → (c : EReal) < r → Tendsto (fun k => -(n * log (L.chance (a k) (b k) l r))) u (𝓝 0) := fun k1 k2 => by
        have := (((after r k2).sub (before l k1)).log (by norm_num)).const_mul n |>.neg
        simpa [Law.chance] using this
      by_cases c1 : (LineRow.mk (.within p q) l r n).EndsAt c
      · obtain ⟨e, hr⟩ := id c1
        obtain rfl : q = c := e
        simp only [if_pos c1, if_neg (hn c1), zero_mul, add_zero]
        refine fun e he => ((win (g1.trans_lt g2) hr).under e he).mp (h0.mono fun k hk hw => ?_)
        refine le_trans ?_ hw
        have k1 : L.chance (a k) (b k) p c ≤ L.F (a k * c + b k) := by
          have := L.upTo_nonneg (a k) (b k) p; unfold Law.chance; rw [Law.upTo_coe]; linarith
        have := mul_le_mul_of_nonneg_left (log_le_log (L.chance_pos hk (b k) g2) k1) n0.le
        simp only [Law.add, Law.seen]; linarith
      · by_cases c2 : (LineRow.mk (.within p q) l r n).StartsAt c
        · obtain ⟨e, hr⟩ := id c2
          obtain rfl : p = c := e
          simp only [if_pos c2, if_neg c1, zero_mul, zero_add]
          refine fun e he => ((win hr (g2.trans_le g3)).under e he).mp (h0.mono fun k hk hw => ?_)
          refine le_trans ?_ hw
          have k1 : L.chance (a k) (b k) c q ≤ 1 - L.F (a k * c + b k) := by
            have := L.upTo_le_one (a k) (b k) q; unfold Law.chance; rw [Law.upTo_coe]; linarith
          have := mul_le_mul_of_nonneg_left (log_le_log (L.chance_pos hk (b k) g2) k1) n0.le
          simp only [Law.add, Law.seen]; linarith
        · simp only [if_neg c1, if_neg c2, zero_mul, add_zero]
          refine under_le (h0.mono fun k hk' => ?_)
          rw [sub_zero]; exact add_le_zero (LineRow.Legal.fair ⟨n0, g1, g2, g3⟩) hk hk' (b k)
  have hw : 0 ≤ endWeight D c ∧ 0 ≤ startWeight D c := by
    constructor <;> exact Finset.sum_nonneg fun i _ => by split_ifs; exacts [(hD.legal i).1.le, le_rfl]
  have := sum_under (M := M - split (endWeight D c) (startWeight D c)) key ((hM.and h0).mono fun k ⟨hk, hk0⟩ => by
    rw [Finset.sum_sub_distrib, sum_ceiling]
    have := split_best_zero hw.1 hw.2 (L.F_pos (a k * c + b k)) (L.F_lt_one _)
    unfold Law.lik at hk; linarith)
  rw [Finset.sum_const_zero] at this
  linarith

end Surpyval.TruncatedLimitsCeiling
