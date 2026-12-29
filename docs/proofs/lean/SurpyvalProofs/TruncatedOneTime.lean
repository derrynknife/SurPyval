import SurpyvalProofs.TruncatedGather

/-!
# Data that have no best answer: one time explains every row, or the flat law fits them all

**Theorems 3 and 4a** of `docs/proofs/truncated.rst`, for every law that is `Steep`: the seven families, and
each of them with a known hazard ratio, which is their part of **Theorem 21**. Theorem 4a needs nothing of the
law.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedOneTime

open TruncatedDefinitions TruncatedGather

variable {L : Law} {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## The rows -/

/-- Beside one time that explains every row, one by one. -/
lemma explains_iff {t : ℝ} : Explains D t ↔ ∀ i, ((D i).l < (D i).starts → (D i).starts ≤ t) ∧ ((D i).stops < (D i).r → (t : EReal) ≤ (D i).stops) := by
  classical
  simp only [Explains, lastStart, firstEnd, iSup_le_iff, le_iInf_iff, ← forall_and]
  refine forall_congr' fun i => and_congr ?_ ?_
  · unfold insideStart; split_ifs with h <;> simp [h]
  · unfold insideEnd; split_ifs with h <;> simp [h]

/-- A range that says something adds less than `0`. -/
lemma add_range_neg {a : ℝ} (ha : 0 < a) (b : ℝ) {p q l r : EReal} {n : ℝ} (hn : 0 < n) (h1 : l ≤ p) (h2 : p < q) (h3 : q ≤ r)
    (h : l < p ∨ q < r) : L.add a b ⟨.within p q, l, r, n⟩ < 0 := by
  have m := L.upTo_strictMono ha b
  have hlt : L.chance a b p q < L.chance a b l r := by
    unfold Law.chance
    rcases h with h | h
    · have := m h; have := m.monotone h3; linarith
    · have := m h; have := m.monotone h1; linarith
  exact mul_neg_of_pos_of_neg hn (sub_neg.mpr (log_lt_log (L.chance_pos ha b h2) hlt))

lemma lik_neg (hD : Data D) (h0 : ¬ SomeKnown D) {a : ℝ} (ha : 0 < a) (b : ℝ) : L.lik D a b < 0 := by
  have h : ∀ i, L.add a b (D i) < 0 := fun i => by
    have hl := hD.legal i; have hs := hD.speaks i
    have h0 : ∀ y, (D i).seen ≠ .at y := fun y e => h0 ⟨i, y, e⟩
    revert hl hs h0
    generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    intro hl hs h0
    cases seen with
    | «at» y => exact absurd rfl (h0 y)
    | within p q => exact add_range_neg ha b hl.1 hl.2.1 hl.2.2.1 hl.2.2.2 hs
  haveI := hD.nonempty
  exact Finset.sum_neg (fun i _ => h i) Finset.univ_nonempty

/-! ## Theorem 3 -/

/-- A failure at a known time that `t` explains gains without end as the law gathers at `t`. -/
lemma add_known_tends (hL : L.Steep) {t y : ℝ} {l r : EReal} {n : ℝ} (hn : 0 < n) (h1 : l < y) (h2 : (y : EReal) ≤ r)
    (h3 : y ≤ t) (h4 : (y : EReal) < r → t ≤ y) : Tendsto (fun a => L.add a (shift 0 t a) ⟨.at y, l, r, n⟩) atTop atTop := by
  obtain ⟨k, hk, hk2⟩ := hL.left
  -- its density is at least a fixed multiple of `a` times the chance of its window
  obtain ⟨C, hC, hc⟩ : ∃ C, 0 < C ∧ ∀ a, 0 < a → C * a * L.chance a (shift 0 t a) l r ≤ L.dens a (shift 0 t a) y := by
    rcases h3.eq_or_lt with rfl | h3
    · refine ⟨L.f 0, L.pos 0, fun a ha => ?_⟩
      have e : L.dens a (shift 0 y a) y = a * L.f 0 := by unfold Law.dens shift; congr 2; ring
      have := L.chance_le_one a (shift 0 y a) l r
      have := mul_pos (L.pos 0) ha
      rw [e]; nlinarith
    · have hr : r = y := le_antisymm (not_lt.mp fun h => absurd (h4 h) (not_le.mpr h3)) h2
      subst hr
      refine ⟨k, hk, fun a ha => ?_⟩
      have h5 : a * y + shift 0 t a ≤ 0 := by unfold shift; nlinarith
      have h6 := hk2 _ h5
      have h7 : L.chance a (shift 0 t a) l y ≤ L.F (a * y + shift 0 t a) := by
        have := L.upTo_nonneg a (shift 0 t a) l
        simp only [Law.chance, Law.upTo_coe]; linarith
      calc k * a * L.chance a (shift 0 t a) l y ≤ k * a * L.F (a * y + shift 0 t a) := by gcongr
        _ = a * (k * L.F (a * y + shift 0 t a)) := by ring
        _ ≤ a * L.f (a * y + shift 0 t a) := by gcongr
  have grow : Tendsto (fun a : ℝ => n * log (C * a)) atTop atTop :=
    (tendsto_log_atTop.comp (tendsto_id.const_mul_atTop hC)).const_mul_atTop hn
  refine tendsto_atTop_mono' _ ?_ grow
  filter_upwards [eventually_gt_atTop 0] with a ha
  have hw := L.chance_pos ha (shift 0 t a) (h1.trans_le h2)
  have h8 := log_le_log (by positivity) (hc a ha)
  rw [log_mul (by positivity) hw.ne'] at h8
  simp only [Law.add, Law.seen]
  have : log (C * a) ≤ log (L.dens a (shift 0 t a) y) - log (L.chance a (shift 0 t a) l r) := by linarith
  gcongr

/-- Every row is bounded below there. -/
lemma add_bounded_below (hL : L.Steep) (hD : Data D) {t : ℝ} (ht : Explains D t) (i : ι) :
    ∃ m : ℝ, ∀ᶠ a in atTop, m ≤ L.add a (shift 0 t a) (D i) := by
  have hl := hD.legal i; have hx := explains_iff.mp ht i
  revert hl hx
  generalize D i = row
  obtain ⟨seen, l, r, n⟩ := row
  intro hl hx
  cases seen with
  | «at» y =>
    exact ⟨0, (add_known_tends hL hl.1 hl.2.1 hl.2.2 (EReal.coe_le_coe_iff.mp (hx.1 hl.2.1)) fun h => EReal.coe_le_coe_iff.mp (hx.2 h)).eventually_ge_atTop 0⟩
  | within p q =>
    exact ⟨_, (add_range_tends hL 0 n hl.2.1 hl.2.2.1 hl.2.2.2 hx.1 hx.2).eventually (eventually_ge_nhds (sub_one_lt _))⟩

/-- **Theorem 3, with a failure at a known time.** If one time explains every row and some row is a failure at a known time, the
log-likelihood has no upper limit. -/
theorem no_upper_limit (hL : L.Steep) (hD : Data D) {t : ℝ} (ht : Explains D t) (hk : SomeKnown D) (M : ℝ) :
    ∃ a b, 0 < a ∧ M < L.lik D a b := by
  classical
  obtain ⟨i, y, hi⟩ := hk
  choose m hm using fun j => add_bounded_below hL hD ht j
  have h1 : Tendsto (fun a => L.add a (shift 0 t a) (D i)) atTop atTop := by
    have hl := hD.legal i; have hx := explains_iff.mp ht i
    revert hl hx hi
    generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    intro hi hl hx
    obtain rfl : seen = .at y := hi
    exact add_known_tends hL hl.1 hl.2.1 hl.2.2 (EReal.coe_le_coe_iff.mp (hx.1 hl.2.1)) fun h => EReal.coe_le_coe_iff.mp (hx.2 h)
  have h2 : ∀ᶠ a in atTop, ∀ j, m j ≤ L.add a (shift 0 t a) (D j) := eventually_all.mpr hm
  obtain ⟨a, ha, h3, h4⟩ := ((eventually_gt_atTop 0).and (h2.and (h1.eventually_gt_atTop (M - ∑ j ∈ Finset.univ.erase i, m j)))).exists
  refine ⟨a, shift 0 t a, ha, ?_⟩
  have h5 : ∑ j ∈ Finset.univ.erase i, m j ≤ ∑ j ∈ Finset.univ.erase i, L.add a (shift 0 t a) (D j) := Finset.sum_le_sum fun j _ => h3 j
  unfold Law.lik
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  linarith

/-- **Theorem 3, without a failure at a known time.** If `s* < e*` the log-likelihood comes as near to `0` as one likes, and never gets there. -/
theorem near_zero_never_there (hL : L.Steep) (hD : Data D) (h : lastStart D < firstEnd D) (h0 : ¬ SomeKnown D) :
    (∀ a b, 0 < a → L.lik D a b < 0) ∧ ∀ e > 0, ∃ a b, 0 < a ∧ -e < L.lik D a b := by
  refine ⟨fun a b ha => lik_neg hD h0 ha b, fun e he => ?_⟩
  obtain ⟨t, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp h
  have ht : Explains D t := ⟨h1.le, h2.le⟩
  have lim : ∀ i, Tendsto (fun a => L.add a (shift 0 t a) (D i)) atTop (𝓝 0) := fun i => by
    classical
    have hl := hD.legal i; have hx := explains_iff.mp ht i
    have h3 : insideStart (D i) < t := (le_iSup (fun i => insideStart (D i)) i).trans_lt h1
    have h4 : (t : EReal) < insideEnd (D i) := h2.trans_le (iInf_le (fun i => insideEnd (D i)) i)
    have h0 : ∀ y, (D i).seen ≠ .at y := fun y e => h0 ⟨i, y, e⟩
    revert hl hx h3 h4 h0
    generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    intro hl hx h3 h4 h0
    cases seen with
    | «at» y => exact absurd rfl (h0 y)
    | within p q =>
      have := add_range_tends hL 0 n hl.2.1 hl.2.2.1 hl.2.2.2 hx.1 hx.2
      have e : shareAt L 0 t p q l r = 1 := by
        unfold shareAt
        rw [ite_eq_right, ite_eq_right]
        · rintro ⟨rfl, hlt⟩; simp [insideStart, LineRow.starts, hlt] at h3
        · rintro ⟨rfl, hlt⟩; simp [insideEnd, LineRow.stops, hlt] at h4
      simpa [e] using this
  have sum := tendsto_finsetSum Finset.univ fun i _ => lim i
  simp only [Finset.sum_const_zero] at sum
  obtain ⟨a, ha, h5⟩ := ((eventually_gt_atTop 0).and (sum.eventually_const_lt (show -e < 0 by linarith))).exists
  exact ⟨a, _, ha, h5⟩

/-- **Theorem 3.** If one time explains every row, and `s* < e*` or some row is a failure at a known time, there is no highest point. -/
theorem no_best_of_one_time (hL : L.Steep) (hD : Data D) {t : ℝ} (ht : Explains D t) (h : lastStart D < firstEnd D ∨ SomeKnown D) :
    ¬ L.HasBest D := by
  rintro ⟨a, b, ha, hb⟩
  by_cases hk : SomeKnown D
  · obtain ⟨a', b', ha', h'⟩ := no_upper_limit hL hD ht hk (L.lik D a b)
    exact absurd (hb a' b' ha') (not_le.mpr h')
  · obtain ⟨h1, h2⟩ := near_zero_never_there hL hD (h.resolve_right hk) hk
    obtain ⟨a', b', ha', h'⟩ := h2 (-L.lik D a b) (by have := h1 a b ha; linarith)
    exact absurd (hb a' b' ha') (not_le.mpr (by linarith))

/-! ## Theorem 4a -/

/-- **Theorem 4a.** No window has two finite ends, no row has two finite ends (so none is a failure at a known time), and the units without a
window all were found failed or all were running. Then there is no highest point. It holds for every law. -/
theorem no_best_of_flat (L : Law) (hD : Data D) (hw : ∀ i, (D i).l = ⊥ ∨ (D i).r = ⊤) (hr : ∀ i, (D i).starts = ⊥ ∨ (D i).stops = ⊤)
    (h : (∀ i, (D i).l = ⊥ → (D i).r = ⊤ → (D i).starts = ⊥) ∨ ∀ i, (D i).l = ⊥ → (D i).r = ⊤ → (D i).stops = ⊤) : ¬ L.HasBest D := by
  classical
  have h0 : ¬ SomeKnown D := by
    rintro ⟨i, y, e⟩
    have := hr i
    simp [LineRow.starts, LineRow.stops, e] at this
  -- as `a` goes to `0` each row tends to `0`, but for the units without a window
  let g : ℝ → ι → ℝ := fun b i => (D i).n * if (D i).l = ⊥ ∧ (D i).r = ⊤ then if (D i).starts = ⊥ then log (L.F b) else log (1 - L.F b) else 0
  have up : ∀ (b x : ℝ), Tendsto (fun a => L.upTo a b (x : EReal)) (𝓝[>] 0) (𝓝 (L.F b)) := fun b x => by
    have : Continuous fun a : ℝ => L.F (a * x + b) := L.cont_F.comp (by fun_prop)
    have h := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa using h
  have lim : ∀ b i, Tendsto (fun a => L.add a b (D i)) (𝓝[>] 0) (𝓝 (g b i)) := fun b i => by
    have hl := hD.legal i; have hs := hD.speaks i; have hw := hw i; have hr := hr i
    have h0 : ∀ y, (D i).seen ≠ .at y := fun y e => h0 ⟨i, y, e⟩
    simp only [g]
    revert hl hs hw hr h0
    generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    intro hl hs hw hr h0
    have pF := L.F_pos b; have pS : 0 < 1 - L.F b := sub_pos.mpr (L.F_lt_one b)
    cases seen with
    | «at» y => exact absurd rfl (h0 y)
    | within p q =>
      obtain ⟨-, h1, h2, h3⟩ := hl
      simp only [LineRow.Says] at hs
      simp only [LineRow.starts, LineRow.stops] at hw hr ⊢
      refine Tendsto.const_mul n ?_
      simp only [Law.seen, Law.chance]
      rcases hr with rfl | rfl
      · -- found failed by `q`
        obtain rfl : l = ⊥ := le_bot_iff.mp h1
        have hqr : q < r := hs.resolve_left (lt_irrefl _)
        induction q with
        | bot => exact absurd h2 (lt_irrefl _)
        | top => exact absurd hqr not_top_lt
        | coe q =>
          have c1 := ((up b q).sub_const 0).log (by simpa using pF.ne')
          induction r with
          | bot => exact absurd hqr not_lt_bot
          | top => simpa using c1
          | coe r => simpa using c1.sub (((up b r).sub_const 0).log (by simpa using pF.ne'))
      · -- running at `p`
        obtain rfl : r = ⊤ := top_le_iff.mp h3
        have hlp : l < p := hs.resolve_right (lt_irrefl _)
        induction p with
        | bot => exact absurd hlp not_lt_bot
        | top => exact absurd h2 (lt_irrefl _)
        | coe p =>
          have c1 := ((up b p).const_sub 1).log pS.ne'
          induction l with
          | bot => simpa using c1
          | top => exact absurd hlp not_top_lt
          | coe l => simpa using c1.sub (((up b l).const_sub 1).log pS.ne')
  have sum : ∀ b, Tendsto (fun a => L.lik D a b) (𝓝[>] 0) (𝓝 (∑ i, g b i)) := fun b => tendsto_finsetSum _ fun i _ => lim b i
  -- and those as `b` runs off to the side where they all are
  have zero : ∃ f : Filter ℝ, f.NeBot ∧ Tendsto (fun b => ∑ i, g b i) f (𝓝 0) := by
    rcases h with h | h
    · refine ⟨atTop, inferInstance, ?_⟩
      rw [show (0 : ℝ) = ∑ _i : ι, (0 : ℝ) by simp]
      refine tendsto_finsetSum _ fun i _ => ?_
      by_cases c : (D i).l = ⊥ ∧ (D i).r = ⊤
      · have := (L.high.log one_ne_zero).const_mul (D i).n
        simpa [g, c, h i c.1 c.2] using this
      · simp [g, c]
    · refine ⟨atBot, inferInstance, ?_⟩
      rw [show (0 : ℝ) = ∑ _i : ι, (0 : ℝ) by simp]
      refine tendsto_finsetSum _ fun i _ => ?_
      by_cases c : (D i).l = ⊥ ∧ (D i).r = ⊤
      · have hq := h i c.1 c.2
        have hp : (D i).starts ≠ ⊥ := by
          intro e
          have hs := hD.speaks i
          have h0 : ∀ y, (D i).seen ≠ .at y := fun y e => h0 ⟨i, y, e⟩
          revert hs h0 e hq c
          generalize D i = row
          obtain ⟨seen, l, r, n⟩ := row
          intro c hq e hs h0
          cases seen with
          | «at» y => exact h0 y rfl
          | within p q =>
            simp only [LineRow.starts, LineRow.stops] at e hq
            simp only [LineRow.Says, e, hq] at hs
            exact hs.elim not_lt_bot not_top_lt
        have := ((L.low.const_sub 1).log (by norm_num)).const_mul (D i).n
        simpa [g, c, hp] using this
      · simp [g, c]
  rintro ⟨a0, b0, ha0, hbest⟩
  have hneg := lik_neg (L := L) hD h0 ha0 b0
  obtain ⟨f, hf, hz⟩ := zero
  obtain ⟨b, hb⟩ := (hz.eventually_const_lt hneg).exists
  obtain ⟨a, h5, ha⟩ := (((sum b).eventually_const_lt hb).and self_mem_nhdsWithin).exists
  exact absurd (hbest a b ha) (not_le.mpr h5)

/-! ## The seven families, with or without a known hazard ratio -/

/-- **Theorem 3 for the page's laws.** -/
theorem families_no_best_of_one_time (F : Family) (hD : Data D) {t : ℝ} (ht : Explains D t) (h : lastStart D < firstEnd D ∨ SomeKnown D) :
    ¬ F.law.HasBest D := no_best_of_one_time F.steep hD ht h

/-- **Theorem 21, its part on Theorem 3.** With a known hazard ratio nothing changes. -/
theorem ratio_no_best_of_one_time (F : Family) {rho : ℝ} (hr : 0 < rho) (hD : Data D) {t : ℝ} (ht : Explains D t)
    (h : lastStart D < firstEnd D ∨ SomeKnown D) : ¬ (F.law.ratio rho hr).HasBest D := no_best_of_one_time (F.steep.ratio hr) hD ht h

/-- **Theorem 21, its part on Theorem 4a.** -/
theorem ratio_no_best_of_flat (F : Family) {rho : ℝ} (hr : 0 < rho) (hD : Data D) (hw : ∀ i, (D i).l = ⊥ ∨ (D i).r = ⊤)
    (hq : ∀ i, (D i).starts = ⊥ ∨ (D i).stops = ⊤)
    (h : (∀ i, (D i).l = ⊥ → (D i).r = ⊤ → (D i).starts = ⊥) ∨ ∀ i, (D i).l = ⊥ → (D i).r = ⊤ → (D i).stops = ⊤) :
    ¬ (F.law.ratio rho hr).HasBest D := no_best_of_flat _ hD hw hq h

end Surpyval.TruncatedOneTime

#print axioms Surpyval.TruncatedOneTime.no_upper_limit
#print axioms Surpyval.TruncatedOneTime.near_zero_never_there
#print axioms Surpyval.TruncatedOneTime.families_no_best_of_one_time
#print axioms Surpyval.TruncatedOneTime.ratio_no_best_of_one_time
#print axioms Surpyval.TruncatedOneTime.no_best_of_flat
#print axioms Surpyval.TruncatedOneTime.ratio_no_best_of_flat
