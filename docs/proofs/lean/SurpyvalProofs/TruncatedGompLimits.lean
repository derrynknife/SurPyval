import SurpyvalProofs.TruncatedGompRows

/-!
# The Gompertz: what the log-likelihood ends at

**Theorem 16 (a) and (b)** of `docs/proofs/truncated.rst`: `gompertz_limits`, `gompertz_best_of_open_row`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedGompLimits

open TruncatedDefinitions TruncatedMembers TruncatedGomp TruncatedGompRows TruncatedLimitsCeiling TruncatedLimitsRight TruncatedLimits TruncatedLimitsWhole TruncatedGoesOut TruncatedTouch TruncatedTiltEdges TruncatedEnough

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## The parameters -/

/-- The shape, any number, and the rate, above 0. -/
abbrev Gomp : Type := {θ : ℝ × ℝ // 0 < θ.2}

/-- There is a highest point. -/
def GompHasBest (D : ι → LineRow) : Prop := ∃ θ : Gomp, ∀ θ' : Gomp, gompLine D θ'.1.1 θ'.1.2 ≤ gompLine D θ.1.1 θ.1.2

lemma isOpen_gomp : IsOpen {θ : ℝ × ℝ | 0 < θ.2} := isOpen_lt continuous_const continuous_snd

instance : LocallyCompactSpace Gomp := isOpen_gomp.locallyCompactSpace

instance : NoncompactSpace Gomp := ⟨fun hc => by
  obtain ⟨B, hB⟩ := (hc.image (f := fun θ : Gomp => (θ : ℝ × ℝ).1) (by fun_prop)).bddAbove
  have := hB ⟨⟨(B + 1, 1), one_pos⟩, mem_univ _, rfl⟩
  simp only at this
  linarith⟩

lemma out_of_shape {α : Type*} {u : Filter α} {θ : α → Gomp} (h : Tendsto (fun k => |(θ k).1.1|) u atTop) : Tendsto θ u (cocompact Gomp) := by
  refine (hasBasis_cocompact.tendsto_right_iff).mpr fun K hK => ?_
  obtain ⟨B, hB⟩ := (hK.image (f := fun θ : Gomp => |(θ : ℝ × ℝ).1|) (by fun_prop)).bddAbove
  filter_upwards [h.eventually_gt_atTop B] with k hk h'
  exact absurd (hB ⟨θ k, h', rfl⟩) (not_le.mpr hk)

lemma out_of_rate {α : Type*} {u : Filter α} {θ : α → Gomp} (h : Tendsto (fun k => (θ k).1.2) u (𝓝 0)) : Tendsto θ u (cocompact Gomp) := by
  refine (hasBasis_cocompact.tendsto_right_iff).mpr fun K hK => ?_
  rcases K.eq_empty_or_nonempty with rfl | hne
  · exact .of_forall fun k => notMem_empty _
  obtain ⟨m, -, hm⟩ := hK.exists_isMinOn hne (f := fun θ : Gomp => (θ : ℝ × ℝ).2) (by fun_prop)
  filter_upwards [h.eventually (gt_mem_nhds m.2)] with k hk h'
  exact absurd (isMinOn_iff.mp hm _ h') (not_le.mpr hk)

/-- To bound a function far out it is enough to look at sequences. -/
lemma below_of_seq {X : Type*} [TopologicalSpace X] [WeaklyLocallyCompactSpace X] [SigmaCompactSpace X] {f : X → ℝ} {B : EReal} {M : ℝ}
    (h : ∀ θ : ℕ → X, Tendsto θ atTop (cocompact X) → (∀ k, M ≤ f (θ k)) → (M : EReal) ≤ B) (hM : B < M) : ∀ᶠ x in cocompact X, f x < M := by
  by_contra hc
  have hf : ∃ᶠ x in cocompact X, M ≤ f x := fun hn => hc (hn.mono fun x hx => not_le.mp hx)
  obtain ⟨V, hV, hs⟩ := exists_ways (X := X)
  have ex : ∀ k, ∃ x ∈ V k, M ≤ f x := fun k => by
    obtain ⟨x, h1, h2⟩ := (hf.and_eventually (hV k)).exists; exact ⟨x, h2, h1⟩
  choose θ h1 h2 using ex
  exact absurd (h θ (hs θ h1) h2) (not_le.mpr hM)

omit [Fintype ι] in
lemma aged_start (hD : ∀ i, (D i).Legal) (hA : Aged D) (i : ι) : ∃ l : ℝ, (D i).l = l ∧ 0 ≤ l := by
  have h1 := (hD i).fair.window
  have h2 := hA i
  refine ⟨(D i).l.toReal, (EReal.coe_toReal (h1.trans_le le_top).ne fun e => ?_).symm, EReal.toReal_nonneg h2⟩
  rw [e] at h2; exact absurd h2 (by simp)

lemma gomp_cont (hD : ∀ i, (D i).Legal) (hA : Aged D) : Continuous fun θ : Gomp => gompLine D θ.1.1 θ.1.2 := by
  refine continuous_finsetSum _ fun i _ => ?_
  obtain ⟨l, hl, -⟩ := aged_start hD hA i
  have hL := hD i
  have hF := hL.fair
  have cl : ∀ e : EReal, Continuous fun θ : Gomp => live θ.1.1 θ.1.2 l e := fun e => by
    induction e with
    | bot => exact continuous_const
    | top => exact continuous_const
    | coe e => exact continuous_exp.comp ((continuous_snd.comp continuous_subtype_val).mul ((grow_cont l e).comp (continuous_fst.comp continuous_subtype_val))).neg
  refine (Continuous.congr ?_ fun θ => (gompAdd_eq θ.2 hL hl).symm)
  refine continuous_const.mul (Continuous.sub ?_ (Continuous.log (continuous_const.sub (cl _)) fun θ => (sub_pos.mpr (live_lt_one θ.2 (hl ▸ hF.window))).ne'))
  cases es : (D i).seen with
  | «at» y =>
    refine Continuous.log (((continuous_snd.comp continuous_subtype_val).mul (continuous_exp.comp ((continuous_fst.comp continuous_subtype_val).mul continuous_const))).mul (cl y)) fun θ => ?_
    exact (mul_pos (mul_pos θ.2 (exp_pos _)) (exp_pos _)).ne'
  | within p q =>
    refine Continuous.log ((cl p).sub (cl q)) fun θ => ?_
    have hpq := hF.range p q es
    have hp : (l : EReal) ≤ p := by have := hF.first; rwa [LineRow.starts, es, hl] at this
    lift p to ℝ using ⟨(hpq.trans_le le_top).ne, ((EReal.bot_lt_coe l).trans_le hp).ne'⟩
    induction q with
    | bot => exact absurd hpq not_lt_bot
    | top => simp only [live_top, sub_zero]; exact (exp_pos _).ne'
    | coe q =>
      dsimp only
      rw [live_split]
      exact (mul_pos (exp_pos _) (sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos θ.2 (grow_pos _ (EReal.coe_lt_coe_iff.mp hpq))))))).ne'

/-! ## The limits -/

/-- A unit still running at an age after its entry, in a window without an end. -/
def RunRow (row : LineRow) : Prop := row.l < row.starts ∧ row.stops = ⊤

/-- One found failed, in a window without an end. -/
def FoundRow (row : LineRow) : Prop := row.starts = row.l ∧ row.r = ⊤

omit [Fintype ι] in
/-- *Failure at entry or never* is not ruled out: every row that starts inside its window is of a unit still running without an upper limit, and none of these entered before a unit without an upper limit that was found failed. -/
def EntryAllowed (D : ι → LineRow) : Prop := (∀ i, (D i).l < (D i).starts → (D i).stops = ⊤) ∧ ∀ i j, RunRow (D i) → FoundRow (D j) → (D j).l ≤ (D i).l

open Classical in
/-- The weight of the units found failed, without an upper limit, that entered at `c`. -/
noncomputable def foundAt (D : ι → LineRow) (c : ℝ) : ℝ := ∑ i, if FoundRow (D i) ∧ (D i).l = c then (D i).n else 0

open Classical in
/-- The weight of those still running that entered at `c`. -/
noncomputable def runAt (D : ι → LineRow) (c : ℝ) : ℝ := ∑ i, if RunRow (D i) ∧ (D i).l = c then (D i).n else 0

omit [Fintype ι] in
/-- Units of the two kinds entered at the age `c`. -/
def BothAt (D : ι → LineRow) (c : ℝ) : Prop := (∃ i, FoundRow (D i) ∧ (D i).l = c) ∧ ∃ i, RunRow (D i) ∧ (D i).l = c

/-- The values that the log-likelihood can tend to: `T`; *next to no failures*, the density `exp (a * y)` with any `a` inside the windows with an upper limit; *failure at entry or never*, 0, or the best split where units of the two kinds
entered at one age. -/
def gompValues (D : ι → LineRow) : Set EReal :=
  {x | ∃ c : ℝ, Touched D c ∧ x = (split (endWeight D c) (startWeight D c) : ℝ)} ∪ {x | RiseAllowed D ∧ ∃ a : ℝ, x = (riseEdge TruncatedTilt.gamma D a : ℝ)} ∪
    {x | EntryAllowed D ∧ (((¬ ∃ c, BothAt D c) ∧ x = 0) ∨ ∃ c, BothAt D c ∧ x = (split (foundAt D c) (runAt D c) : ℝ))}

/-- The best of them. -/
noncomputable def gompTop (D : ι → LineRow) : EReal := sSup (gompValues D)

lemma le_gompTop {M x : ℝ} (h : (x : EReal) ∈ gompValues D) (hM : M ≤ x) : (M : EReal) ≤ gompTop D := (EReal.coe_le_coe_iff.mpr hM).trans (le_sSup h)

section Ways

variable {u : Filter ℕ} [u.NeBot] {a r : ℕ → ℝ}

/-- The rate goes to 0, the shape to a number. -/
lemma low_way (hD : ∀ i, (D i).Legal) (hA : Aged D) (h0 : ∀ k, 0 < r k) {a0 : ℝ} (ha : Tendsto a u (𝓝 a0)) (hr : Tendsto r u (𝓝 0)) {M : ℝ} (hM : ∀ k, M ≤ gompLine D (a k) (r k)) :
    RiseAllowed D ∧ M ≤ riseEdge TruncatedTilt.gamma D a0 := by
  classical
  have key : ∀ i, Under u (fun k => gompAdd (a k) (r k) (D i)) (if (D i).r = ⊤ then 0 else TruncatedTilt.gamma.add (a0, 0) (D i)) := fun i => by
    obtain ⟨l, hl, -⟩ := aged_start hD hA i
    by_cases hr' : (D i).r = ⊤
    · rw [if_pos hr']
      by_cases hs : (D i).stops = ⊤
      · exact (low_run h0 ha hr (hD i) hl hs).under
      · exact (low_lost h0 ha hr (hD i) hl hr' hs).under_bot 0
    · rw [if_neg hr']
      exact (low_tends h0 ha hr (hD i) hl (EReal.coe_toReal hr' (bot_le.trans_lt (hD i).fair.window).ne').symm).under
  refine ⟨fun i hr' => by_contra fun hs => ?_, sum_under key (.of_forall hM)⟩
  obtain ⟨l, hl, -⟩ := aged_start hD hA i
  exact none_lost key (.of_forall hM) i (low_lost h0 ha hr (hD i) hl hr' hs)

/-- The rate grows without end, the shape goes to a number. -/
lemma high_way (hD : Data D) (hA : Aged D) (hN : NoTime D) (h0 : ∀ k, 0 < r k) {a0 : ℝ} (ha : Tendsto a u (𝓝 a0)) (hr : Tendsto r u atTop) {M : ℝ} (hM : ∀ k, M ≤ gompLine D (a k) (r k)) : False := by
  have key : ∀ i, Under u (fun k => gompAdd (a k) (r k) (D i)) 0 := fun i => by
    obtain ⟨l, hl, -⟩ := aged_start hD.legal hA i
    by_cases hk : ∃ y, (D i).seen = .at y
    · obtain ⟨y, e⟩ := hk
      have hly : l < y := by
        have := hD.legal i
        revert this hl e; generalize D i = row; intro hl e h
        obtain ⟨seen, l', r', n⟩ := row
        obtain rfl : seen = .at y := e
        obtain rfl : l' = l := hl
        exact EReal.coe_lt_coe_iff.mp h.2.1
      exact (high_lost h0 ha hr (hD.legal i) hl (p := y) (by simp [LineRow.starts, e]) hly).under_bot 0
    · exact under_le (.of_forall fun k => gomp_range_le _ (h0 k) (hD.legal i) (hA i) fun y e => hk ⟨y, e⟩)
  obtain ⟨i, -, p, -, -, hp, hlp, -⟩ := no_time_rows hD hN
  obtain ⟨l, hl, -⟩ := aged_start hD.legal hA i
  exact none_lost key (.of_forall hM) i (high_lost h0 ha hr (hD.legal i) hl hp (EReal.coe_lt_coe_iff.mp (hl ▸ hlp)))

/-- The shape grows without end: the smallest value's law, which gathers. -/
lemma steep_way (hD : Data D) (hA : Aged D) (hN : NoTime D) (h0 : ∀ k, 0 < r k) (ha : Tendsto a u atTop) {M : ℝ} (hM : ∀ k, M ≤ gompLine D (a k) (r k)) :
    ∃ c, Touched D c ∧ M ≤ split (endWeight D c) (startWeight D c) := by
  classical
  obtain ⟨k0, hk0⟩ := (ha.eventually_gt_atTop 0).exists
  let σ : ℕ → ℕ := fun k => if 0 < a k then k else k0
  have s0 : ∀ k, 0 < a (σ k) := fun k => by simp only [σ]; split_ifs with h; exacts [h, hk0]
  have s1 : Tendsto (fun k => a (σ k)) u atTop := ha.congr' (by
    filter_upwards [ha.eventually_gt_atTop 0] with k hk
    simp only [σ, if_pos hk])
  have hO : EndsAllowed smallest D := .inl TruncatedRates.smallest_ownEnd
  refine steep_split (L := smallest) (u := u) (a := fun k => a (σ k)) (b := fun k => log (r (σ k) / a (σ k))) Family.smallest.tame (hO.steepFalls Family.smallest.tame hD) hD hN s0 s1 fun k => ?_
  have p := div_pos (h0 (σ k)) (s0 k)
  rw [gomp_smallest hD.legal hA (s0 k), exp_log p, mul_div_cancel₀ _ (s0 k).ne']; exact hM _

omit [u.NeBot] [Fintype ι] in
lemma known_inside (hD : ∀ i, (D i).Legal) {i : ι} {y : ℝ} (e : (D i).seen = .at y) : (D i).l < (D i).starts ∧ (D i).stops ≠ ⊤ := by
  have := hD i
  revert this e; generalize D i = row; intro e h
  obtain ⟨seen, l', r', n⟩ := row
  obtain rfl : seen = .at y := e
  exact ⟨h.2.1, EReal.coe_ne_top y⟩

omit [u.NeBot] [Fintype ι] in
lemma found_ends (hD : Data D) {i : ι} {l : ℝ} (hl : (D i).l = l) (h : FoundRow (D i)) : ∃ q : ℝ, (D i).seen = .within l q ∧ l < q := by
  have h1 := hD.legal i; have h2 := hD.speaks i
  revert h1 h2 hl h; generalize D i = row; intro hl h h1 h2
  obtain ⟨seen, l', r', n⟩ := row
  obtain rfl : l' = l := hl
  obtain ⟨e1, e2⟩ := h
  cases seen with
  | «at» y => exact absurd (show (y : EReal) = l from e1) h1.2.1.ne'
  | within p q =>
    obtain rfl : p = l := e1
    obtain rfl : r' = ⊤ := e2
    have hq : q < ⊤ := h2.resolve_left (lt_irrefl _)
    have hlq : (l : EReal) < q := h1.2.2.1
    refine ⟨q.toReal, ?_, ?_⟩
    · simp only [EReal.coe_toReal hq.ne (bot_le.trans_lt hlq).ne']
    · rw [← EReal.coe_lt_coe_iff, EReal.coe_toReal hq.ne (bot_le.trans_lt hlq).ne']; exact hlq

/-- The shape falls without end. -/
lemma entry_way (hD : Data D) (hA : Aged D) (h0 : ∀ k, 0 < r k) (ha : Tendsto a u atBot) {M : ℝ} (hM : ∀ k, M ≤ gompLine D (a k) (r k)) :
    EntryAllowed D ∧ M ≤ 0 ∧ ∀ c, BothAt D c → M ≤ split (foundAt D c) (runAt D c) := by
  classical
  have start : ∀ i, (D i).l < (D i).starts → ∃ p : ℝ, (D i).starts = p := fun i h => TruncatedFour.real_start (hD.legal i) h
  have lost : ∀ i, (D i).l < (D i).starts → (D i).stops ≠ ⊤ → Tendsto (fun k => gompAdd (a k) (r k) (D i)) u atBot := fun i h1 h2 => by
    obtain ⟨l, hl, -⟩ := aged_start hD.legal hA i
    obtain ⟨p, hp⟩ := start i h1
    exact entry_lost h0 ha (hD.legal i) hl hp (by rw [hl, hp] at h1; exact EReal.coe_lt_coe_iff.mp h1) h2
  have key : ∀ i, Under u (fun k => gompAdd (a k) (r k) (D i)) 0 := fun i => by
    by_cases hk : ∃ y, (D i).seen = .at y
    · obtain ⟨y, e⟩ := hk
      exact (lost i (known_inside hD.legal e).1 (known_inside hD.legal e).2).under_bot 0
    · exact under_le (.of_forall fun k => gomp_range_le _ (h0 k) (hD.legal i) (hA i) fun y e => hk ⟨y, e⟩)
  have one : ∀ i, (D i).l < (D i).starts → (D i).stops = ⊤ := fun i h1 => by_contra fun h2 => none_lost key (.of_forall hM) i (lost i h1 h2)
  -- so every row is a range, and adds 0 at most
  have le0 : ∀ i k, gompAdd (a k) (r k) (D i) ≤ 0 := fun i k => gomp_range_le _ (h0 k) (hD.legal i) (hA i) fun y e =>
    (known_inside hD.legal e).2 (one i (known_inside hD.legal e).1)
  have each : ∀ i k, M ≤ gompAdd (a k) (r k) (D i) := fun i k => (hM k).trans (by
    have := Finset.sum_le_sum_of_subset_of_nonneg (f := fun i => -gompAdd (a k) (r k) (D i)) (Finset.subset_univ {i}) fun j _ _ => neg_nonneg.mpr (le0 j k)
    rw [Finset.sum_neg_distrib, Finset.sum_neg_distrib, Finset.sum_singleton] at this
    unfold gompLine; linarith)
  have hneg : ∀ᶠ k in u, a k < 0 := ha.eventually_lt_atBot 0
  -- of a unit still running the hazard from its entry on is bounded
  have bound : ∀ i, RunRow (D i) → ∀ l : ℝ, (D i).l = l → ∀ᶠ k in u, whole (a k) (r k) l ≤ 2 * -M / (D i).n := fun i hi l hl => by
    obtain ⟨p, hp⟩ := start i hi.1
    have hlp : l < p := by have := hi.1; rw [hl, hp] at this; exact EReal.coe_lt_coe_iff.mp this
    filter_upwards [hneg, (entry_small ha hlp).eventually (ge_mem_nhds (show (0 : ℝ) < 1 / 2 by norm_num))] with k k1 k2
    have := each i k
    rw [entry_run k1 (h0 k) (hD.legal i) hl hp hi.2] at this
    have hn := (hD.legal i).1
    have w := whole_pos k1 (h0 k) l
    rw [le_div_iff₀ hn]
    nlinarith [mul_pos hn w]
  have ratio : ∀ l l' : ℝ, ∀ k, whole (a k) (r k) l' = whole (a k) (r k) l * exp (a k * (l' - l)) := fun l l' k => by
    have : exp (a k * l') = exp (a k * l) * exp (a k * (l' - l)) := by rw [← exp_add]; congr 1; ring
    unfold whole; rw [this]; ring
  have two : ∀ i j, RunRow (D i) → FoundRow (D j) → (D j).l ≤ (D i).l := fun i j hi hj => by
    by_contra hc
    obtain ⟨l, hl, -⟩ := aged_start hD.legal hA i
    obtain ⟨l', hl', -⟩ := aged_start hD.legal hA j
    have hll : l < l' := by rw [hl, hl'] at hc; exact EReal.coe_lt_coe_iff.mp (not_le.mp hc)
    obtain ⟨q, hq, hlq⟩ := found_ends hD hl' hj
    -- the hazard of the other tends to 0
    have g0 : Tendsto (fun k => whole (a k) (r k) l') u (𝓝 0) := by
      have := (entry_small ha hll).const_mul (2 * -M / (D i).n)
      rw [mul_zero] at this
      refine squeeze_zero' ?_ ?_ this
      · filter_upwards [hneg] with k k1; exact (whole_pos k1 (h0 k) l').le
      · filter_upwards [bound i hi l hl] with k k1
        rw [ratio l l']; gcongr
    have hj0 : Tendsto (fun k => gompAdd (a k) (r k) (D j)) u atBot := by
      have hg : Tendsto (fun k => log (whole (a k) (r k) l')) u atBot := tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨g0, by
        filter_upwards [hneg] with k k1; exact whole_pos k1 (h0 k) l'⟩)
      refine tendsto_atBot_mono' u ?_ (hg.const_mul_atBot (hD.legal j).1)
      filter_upwards [hneg] with k k1
      rw [entry_found k1 (h0 k) (hD.legal j) hl' hq hj.2]
      have w := whole_pos k1 (h0 k) l'
      have E1 : exp (a k * (q - l')) < 1 := exp_lt_one_iff.mpr (mul_neg_of_neg_of_pos k1 (sub_pos.mpr hlq))
      have E0 := exp_pos (a k * (q - l'))
      have x0 : 0 < whole (a k) (r k) l' * (1 - exp (a k * (q - l'))) := mul_pos w (by linarith)
      refine mul_le_mul_of_nonneg_left (log_le_log (sub_pos.mpr (exp_lt_one_iff.mpr (by linarith))) ?_) (hD.legal j).1.le
      have := add_one_le_exp (-(whole (a k) (r k) l' * (1 - exp (a k * (q - l')))))
      nlinarith
    obtain ⟨k, hk⟩ := (hj0.eventually_lt_atBot M).exists
    exact absurd (each j k) (not_le.mpr hk)
  refine ⟨⟨one, two⟩, ?_, fun c hc => ?_⟩
  · obtain ⟨k⟩ : Nonempty ℕ := ⟨0⟩
    exact (hM k).trans (Finset.sum_nonpos fun i _ => le0 i k)
  · obtain ⟨-, i0, hi0, hc0⟩ := hc
    -- what each row adds but for its part in the split
    let g : ι → ℕ → ℝ := fun i k => gompAdd (a k) (r k) (D i) - ((if FoundRow (D i) ∧ (D i).l = c then (D i).n else 0) * log (1 - exp (-whole (a k) (r k) c)) + (if RunRow (D i) ∧ (D i).l = c then (D i).n else 0) * -whole (a k) (r k) c)
    have hg : ∀ i, Under u (g i) 0 := fun i => by
      have excl : RunRow (D i) → ¬ FoundRow (D i) := fun h1 h2 => h1.1.ne' h2.1
      by_cases h1 : RunRow (D i) ∧ (D i).l = c
      · obtain ⟨p, hp⟩ := start i h1.1.1
        have hlp : c < p := by have := h1.1.1; rw [h1.2, hp] at this; exact EReal.coe_lt_coe_iff.mp this
        have s := ((entry_small ha hlp).const_mul (2 * -M / (D i0).n)).const_mul (D i).n
        rw [mul_zero, mul_zero] at s
        have hn := (hD.legal i).1
        intro e he
        filter_upwards [s.under e he, hneg, bound i0 hi0 c hc0] with k k1 k2 k3
        simp only [g, if_pos h1, if_neg (fun h => excl h1.1 h.1 : ¬ (FoundRow (D i) ∧ (D i).l = c)), zero_mul, zero_add]
        rw [entry_run k2 (h0 k) (hD.legal i) h1.2 hp h1.1.2]
        have : (D i).n * (whole (a k) (r k) c * exp (a k * (p - c))) ≤ (D i).n * (2 * -M / (D i0).n * exp (a k * (p - c))) := by gcongr
        linarith
      · by_cases h2 : FoundRow (D i) ∧ (D i).l = c
        · refine under_le ?_
          filter_upwards [hneg] with k k1
          obtain ⟨q, hq, hlq⟩ := found_ends hD h2.2 h2.1
          simp only [g, if_neg h1, if_pos h2, zero_mul, add_zero]
          rw [entry_found k1 (h0 k) (hD.legal i) h2.2 hq h2.1.2, sub_nonpos]
          have w := whole_pos k1 (h0 k) c
          have E1 : exp (a k * (q - c)) < 1 := exp_lt_one_iff.mpr (mul_neg_of_neg_of_pos k1 (sub_pos.mpr hlq))
          have E0 := exp_pos (a k * (q - c))
          have x0 : 0 < whole (a k) (r k) c * (1 - exp (a k * (q - c))) := mul_pos w (by linarith)
          refine mul_le_mul_of_nonneg_left (log_le_log (sub_pos.mpr (exp_lt_one_iff.mpr (by linarith))) ?_) (hD.legal i).1.le
          gcongr; nlinarith
        · refine under_le (.of_forall fun k => ?_)
          simp only [g, if_neg h1, if_neg h2, zero_mul, add_zero, sub_zero]; exact le0 i k
    have big : ∀ᶠ k in u, M - split (foundAt D c) (runAt D c) ≤ ∑ i, g i k := by
      filter_upwards [hneg] with k k1
      have w := whole_pos k1 (h0 k) c
      have n1 : 0 ≤ foundAt D c := Finset.sum_nonneg fun i _ => by split_ifs; exacts [(hD.legal i).1.le, le_rfl]
      have n2 : 0 ≤ runAt D c := Finset.sum_nonneg fun i _ => by split_ifs; exacts [(hD.legal i).1.le, le_rfl]
      have s := split_best_zero n1 n2 (x := 1 - exp (-whole (a k) (r k) c)) (sub_pos.mpr (exp_lt_one_iff.mpr (by linarith))) (sub_lt_self _ (exp_pos _))
      rw [sub_sub_cancel, log_exp] at s
      simp only [g]
      rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
      have := hM k
      unfold gompLine at this
      unfold foundAt runAt at s ⊢
      linarith
    have := sum_under hg big
    simp only [Finset.sum_const_zero] at this
    linarith

end Ways

end Surpyval.TruncatedGompLimits
