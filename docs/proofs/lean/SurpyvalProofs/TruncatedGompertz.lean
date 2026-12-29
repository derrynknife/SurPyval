import SurpyvalProofs.TruncatedGompLimits

/-!
# The Gompertz, seen through windows

**Theorem 16** of `docs/proofs/truncated.rst`: `gompertz_limits` (a), `gompertz_best_of_open_row` (b), `gompertz_window_one_time` and `gompertz_window_touch` (c). Part (d) is in `TruncatedGompKnown.lean`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedGompertz

open TruncatedDefinitions TruncatedMembers TruncatedGomp TruncatedGompRows TruncatedLimitsCeiling TruncatedLimitsRight TruncatedLimits TruncatedLimitsWhole TruncatedGoesOut TruncatedTouch TruncatedTiltEdges TruncatedEnough
  TruncatedGompLimits

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## Each limit is reached -/

omit [Fintype ι] in
lemma member_near {f : Gomp → ℝ} {u : Filter ℕ} [u.NeBot] {θ : ℕ → Gomp} (ho : Tendsto θ u (cocompact Gomp)) {x y : ℝ} (h : Tendsto (fun k => f (θ k)) u (𝓝 x)) (hy : y < x) : ∃ᶠ θ in cocompact Gomp, y < f θ :=
  ho.frequently (h.eventually (lt_mem_nhds hy)).frequently

/-- `T`. -/
lemma near_touch (hD : Data D) (hA : Aged D) {c : ℝ} (hc : Touched D c) {y : ℝ} (hy : y < split (endWeight D c) (startWeight D c)) :
    ∃ᶠ θ : Gomp in cocompact Gomp, y < gompLine D θ.1.1 θ.1.2 := by
  obtain ⟨h1, h2⟩ := both_weights_pos hD hc.1 hc.2.1
  obtain ⟨z, hz⟩ := touch_tends Family.smallest.steep hD hc.2.2 ⟨hc.1.le, hc.2.1.ge⟩ h1 h2
  have at' : Tendsto (fun k : ℕ => (k : ℝ) + 1) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  let θ : ℕ → Gomp := fun k => ⟨((k : ℝ) + 1, ((k : ℝ) + 1) * exp (TruncatedGather.shift z c ((k : ℝ) + 1))), by positivity⟩
  refine member_near (θ := θ) (out_of_shape (tendsto_abs_atTop_atTop.comp at')) ((hz.comp at').congr fun k => ?_) hy
  exact gomp_smallest hD.legal hA (by positivity) _

/-- Next to no failures. -/
lemma near_low (hD : ∀ i, (D i).Legal) (hA : Aged D) (hR : RiseAllowed D) (a : ℝ) {y : ℝ} (hy : y < riseEdge TruncatedTilt.gamma D a) : ∃ᶠ θ : Gomp in cocompact Gomp, y < gompLine D θ.1.1 θ.1.2 := by
  classical
  have hr : Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have h0 : ∀ k : ℕ, 0 < 1 / ((k : ℝ) + 1) := fun k => by positivity
  let θ : ℕ → Gomp := fun k => ⟨(a, 1 / ((k : ℝ) + 1)), h0 k⟩
  refine member_near (θ := θ) (out_of_rate hr) (tendsto_finsetSum _ fun i _ => ?_) hy
  obtain ⟨l, hl, -⟩ := aged_start hD hA i
  by_cases hr' : (D i).r = ⊤
  · rw [if_pos hr']; exact low_run h0 tendsto_const_nhds hr (hD i) hl (hR i hr')
  · rw [if_neg hr']; exact low_tends h0 tendsto_const_nhds hr (hD i) hl (EReal.coe_toReal hr' (bot_le.trans_lt (hD i).fair.window).ne').symm

/-- Failure at entry or never, with the split at the age `m`: a unit that entered there fails at once with the chance `1 - exp (-g)`. -/
lemma entry_tends (hD : Data D) (hA : Aged D) (hE : EntryAllowed D) {m g : ℝ} (hg : 0 < g) (h1 : ∀ i, FoundRow (D i) → (D i).l ≤ m) (h2 : ∀ i, RunRow (D i) → (m : EReal) ≤ (D i).l) :
    ∃ θ : ℕ → Gomp, Tendsto θ atTop (cocompact Gomp) ∧ Tendsto (fun k => gompLine D (θ k).1.1 (θ k).1.2) atTop (𝓝 (foundAt D m * log (1 - exp (-g)) + runAt D m * -g)) := by
  classical
  let a : ℕ → ℝ := fun k => -((k : ℝ) + 1)
  have an : ∀ k, a k < 0 := fun k => by simp only [a]; have : (0 : ℝ) ≤ k := k.cast_nonneg; linarith
  have at' : Tendsto (fun k : ℕ => (k : ℝ) + 1) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  have ha : Tendsto a atTop atBot := tendsto_neg_atTop_atBot.comp at'
  let r : ℕ → ℝ := fun k => g * -a k * exp (-(a k * m))
  have h0 : ∀ k, 0 < r k := fun k => mul_pos (mul_pos hg (neg_pos.mpr (an k))) (exp_pos _)
  have wh : ∀ l k, whole (a k) (r k) l = g * exp (a k * (l - m)) := fun l k => by
    have : exp (a k * (l - m)) = exp (a k * l) * exp (-(a k * m)) := by rw [← exp_add]; congr 1; ring
    simp only [whole, r]; rw [this]; have := (an k).ne; field_simp
  refine ⟨fun k => ⟨(a k, r k), h0 k⟩, out_of_shape (tendsto_abs_atBot_atTop.comp ha), ?_⟩
  have key : ∀ i, Tendsto (fun k => gompAdd (a k) (r k) (D i)) atTop (𝓝 ((if FoundRow (D i) ∧ (D i).l = m then (D i).n else 0) * log (1 - exp (-g)) + (if RunRow (D i) ∧ (D i).l = m then (D i).n else 0) * -g)) := fun i => by
    obtain ⟨l, hl, -⟩ := aged_start hD.legal hA i
    have hL := hD.legal i
    by_cases c1 : (D i).l < (D i).starts
    · -- still running
      have hr : RunRow (D i) := ⟨c1, hE.1 i c1⟩
      have nf : ¬ (FoundRow (D i) ∧ (D i).l = m) := fun h => c1.ne' h.1.1
      obtain ⟨p, hp⟩ := TruncatedFour.real_start hL c1
      have hlp : l < p := by rw [hl, hp] at c1; exact EReal.coe_lt_coe_iff.mp c1
      have hml : m ≤ l := by have := h2 i hr; rw [hl] at this; exact EReal.coe_le_coe_iff.mp this
      simp only [entry_run (an _) (h0 _) hL hl hp hr.2, wh, if_neg nf, zero_mul, zero_add]
      have s := entry_small ha hlp
      rcases hml.eq_or_lt with e | hml
      · rw [if_pos ⟨hr, by rw [hl, e]⟩]
        have := (((s.const_sub 1).const_mul ((D i).n * g))).neg
        rw [sub_zero, mul_one] at this
        have e0 : -((D i).n * g) = (D i).n * -g := by ring
        rw [e0] at this
        exact this.congr fun k => by rw [e, sub_self, mul_zero, exp_zero, mul_one]
      · rw [if_neg fun h => hml.ne' (EReal.coe_eq_coe_iff.mp (hl.symm.trans h.2)), zero_mul]
        have := ((((entry_small ha hml).const_mul g).const_mul (D i).n).mul (s.const_sub 1)).neg
        simpa using this
    · have nr : ¬ (RunRow (D i) ∧ (D i).l = m) := fun h => c1 h.1.1
      have es : (D i).starts = (D i).l := le_antisymm (not_lt.mp c1) hL.fair.first
      rw [if_neg nr, zero_mul, add_zero]
      by_cases c2 : (D i).r = ⊤
      · -- found failed
        have hf : FoundRow (D i) := ⟨es, c2⟩
        obtain ⟨q, hq, hlq⟩ := found_ends hD hl hf
        have hml : l ≤ m := by have := h1 i hf; rw [hl] at this; exact EReal.coe_le_coe_iff.mp this
        simp only [entry_found (an _) (h0 _) hL hl hq c2, wh]
        have s := (entry_small ha hlq).const_sub 1
        rw [sub_zero] at s
        rw [mul_comm]
        rcases hml.eq_or_lt with e | hml
        · rw [if_pos ⟨hf, by rw [hl, e]⟩, mul_comm]
          have lim : Tendsto (fun k => 1 - exp (-(g * (1 - exp (a k * (q - l)))))) atTop (𝓝 (1 - exp (-(g * 1)))) := ((continuous_exp.tendsto _).comp (s.const_mul g).neg).const_sub 1
          rw [mul_one] at lim
          have := (lim.log (sub_pos.mpr (exp_lt_one_iff.mpr (by linarith))).ne').const_mul (D i).n
          exact this.congr fun k => by rw [e, sub_self, mul_zero, exp_zero, mul_one]
        · rw [if_neg fun h => hml.ne (EReal.coe_eq_coe_iff.mp (hl.symm.trans h.2)), mul_zero]
          have big : Tendsto (fun k => g * exp (a k * (l - m)) * (1 - exp (a k * (q - l)))) atTop atTop := by
            have : Tendsto (fun k => exp (a k * (l - m))) atTop atTop := tendsto_exp_atTop.comp (ha.atBot_mul_const_of_neg (sub_neg.mpr hml))
            exact (this.const_mul_atTop hg).atTop_mul_pos one_pos s
          have lim := (tendsto_exp_neg_atTop_nhds_zero.comp big).const_sub 1
          rw [sub_zero] at lim
          have := (lim.log one_ne_zero).const_mul (D i).n
          rw [log_one, mul_zero] at this
          exact this
      · -- a window with an end
        rw [if_neg fun h => c2 h.1.2, zero_mul]
        have er := (EReal.coe_toReal c2 (bot_le.trans_lt hL.fair.window).ne').symm
        cases ee : (D i).seen with
        | «at» y => exact absurd (known_inside hD.legal ee).1 c1
        | within p q =>
          have hp : p = l := by rw [LineRow.starts, ee, hl] at es; exact es
          have hpq := hL.fair.range p q ee
          have hq : q ≠ ⊤ := fun e => c2 (top_le_iff.mp (by have := hL.fair.last; rwa [LineRow.stops, ee, e] at this))
          lift q to ℝ using ⟨hq, (bot_le.trans_lt hpq).ne'⟩
          exact entry_stay h0 ha hL hl (by rw [ee, hp]) er
  have := tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) => key i
  rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul] at this
  exact this

/-- Between the two kinds, where no two entered at one age, there is a free age. -/
lemma entry_between (hD : ∀ i, (D i).Legal) (hA : Aged D) (hE : EntryAllowed D) (hb : ¬ ∃ c, BothAt D c) : ∃ m : ℝ, (∀ i, FoundRow (D i) → (D i).l < m) ∧ ∀ i, RunRow (D i) → (m : EReal) < (D i).l := by
  classical
  set F : EReal := Finset.univ.sup fun i => if FoundRow (D i) then (D i).l else ⊥ with hF
  set R : EReal := Finset.univ.inf fun i => if RunRow (D i) then (D i).l else ⊤ with hR
  have f1 : ∀ i, FoundRow (D i) → (D i).l ≤ F := fun i h => by
    have := Finset.le_sup (f := fun i => if FoundRow (D i) then (D i).l else ⊥) (Finset.mem_univ i)
    simp only [if_pos h] at this; exact this
  have r1 : ∀ i, RunRow (D i) → R ≤ (D i).l := fun i h => by
    have := Finset.inf_le (f := fun i => if RunRow (D i) then (D i).l else ⊤) (Finset.mem_univ i)
    simp only [if_pos h] at this; exact this
  have lt : F < R := by
    rw [hF, Finset.sup_lt_iff]
    · intro i _
      split_ifs with h
      · rw [hR, Finset.lt_inf_iff ((hD i).fair.window.trans_le le_top)]
        intro j _
        split_ifs with h'
        · refine lt_of_le_of_ne (hE.2 j i h' h) fun e => ?_
          obtain ⟨l, hl, -⟩ := aged_start hD hA i
          exact hb ⟨l, ⟨i, h, hl⟩, j, h', e ▸ hl⟩
        · exact (hD i).fair.window.trans_le le_top
      · rw [hR, Finset.lt_inf_iff bot_lt_top]
        intro j _
        split_ifs with h'
        · obtain ⟨l, hl, -⟩ := aged_start hD hA j
          rw [hl]; exact EReal.bot_lt_coe l
        · exact bot_lt_top
    · rw [hR, Finset.lt_inf_iff bot_lt_top]
      intro j _
      split_ifs with h'
      · obtain ⟨l, hl, -⟩ := aged_start hD hA j
        rw [hl]; exact EReal.bot_lt_coe l
      · exact bot_lt_top
  obtain ⟨m, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp lt
  exact ⟨m, fun i h => (f1 i h).trans_lt h1, fun i h => h2.trans_le (r1 i h)⟩

/-- Failure at entry or never. -/
lemma near_entry (hD : Data D) (hA : Aged D) (hE : EntryAllowed D) {x y : ℝ} (hx : ((¬ ∃ c, BothAt D c) ∧ x = 0) ∨ ∃ c, BothAt D c ∧ x = split (foundAt D c) (runAt D c)) (hy : y < x) :
    ∃ᶠ θ : Gomp in cocompact Gomp, y < gompLine D θ.1.1 θ.1.2 := by
  classical
  rcases hx with ⟨hb, rfl⟩ | ⟨c, hb, rfl⟩
  · obtain ⟨m, h1, h2⟩ := entry_between hD.legal hA hE hb
    obtain ⟨θ, ho, ht⟩ := entry_tends hD hA hE one_pos (fun i h => (h1 i h).le) fun i h => (h2 i h).le
    have e1 : foundAt D m = 0 := Finset.sum_eq_zero fun i _ => if_neg fun h => (h1 i h.1).ne h.2
    have e2 : runAt D m = 0 := Finset.sum_eq_zero fun i _ => if_neg fun h => (h2 i h.1).ne' h.2
    rw [e1, e2, zero_mul, zero_mul, zero_add] at ht
    exact member_near ho ht hy
  · obtain ⟨⟨i, hi, li⟩, j, hj, lj⟩ := hb
    have pos : ∀ {P : ι → Prop} [DecidablePred P] (i : ι), P i → 0 < ∑ i, if P i then (D i).n else 0 := fun {P} _ i h =>
      Finset.sum_pos' (fun i _ => by split_ifs; exacts [(hD.legal i).1.le, le_rfl]) ⟨i, Finset.mem_univ i, by rw [if_pos h]; exact (hD.legal i).1⟩
    have hu : 0 < foundAt D c := pos i ⟨hi, li⟩
    have hv : 0 < runAt D c := pos j ⟨hj, lj⟩
    have s0 : 0 < runAt D c / (foundAt D c + runAt D c) := by positivity
    have s1 : runAt D c / (foundAt D c + runAt D c) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
    obtain ⟨θ, ho, ht⟩ := entry_tends hD hA hE (m := c) (neg_pos.mpr (log_neg s0 s1)) (fun i h => lj ▸ hE.2 j i hj h) fun i' h => li ▸ hE.2 i' i h hi
    rw [neg_neg, exp_log s0] at ht
    have e : 1 - runAt D c / (foundAt D c + runAt D c) = foundAt D c / (foundAt D c + runAt D c) := by field_simp; ring
    rw [e] at ht
    exact member_near ho ht hy

/-! ## Theorem 16 (a) and (b) -/

lemma gomp_ends (hD : Data D) (hA : Aged D) (hN : NoTime D) : Ends (fun θ : Gomp => gompLine D θ.1.1 θ.1.2) (gompTop D) := by
  constructor
  · refine fun M hM => below_of_seq (fun θ ho hl => ?_) hM
    let u := Ultrafilter.of (atTop : Filter ℕ)
    have hu : (u : Filter ℕ) ≤ atTop := Ultrafilter.of_le _
    have ho := ho.mono_left hu
    have h0 : ∀ k, 0 < (θ k).1.2 := fun k => (θ k).2
    rcases ultra_ends u (fun k => (θ k).1.1) with ha | ha | ⟨a0, ha⟩
    · obtain ⟨c, hc, h⟩ := steep_way hD hA hN h0 ha hl
      exact le_gompTop (.inl (.inl ⟨c, hc, rfl⟩)) h
    · obtain ⟨hE, h1, h2⟩ := entry_way hD hA h0 ha hl
      by_cases hb : ∃ c, BothAt D c
      · obtain ⟨c, hb⟩ := hb
        exact le_gompTop (.inr ⟨hE, .inr ⟨c, hb, rfl⟩⟩) (h2 c hb)
      · exact le_gompTop (x := 0) (.inr ⟨hE, .inl ⟨hb, rfl⟩⟩) h1
    · rcases ultra_ends u (fun k => (θ k).1.2) with hr | hr | ⟨r0, hr⟩
      · exact (high_way hD hA hN h0 ha hr hl).elim
      · obtain ⟨k, hk⟩ := (hr.eventually_lt_atBot 0).exists
        exact absurd (h0 k) (not_lt.mpr hk.le)
      · rcases (ge_of_tendsto' hr fun k => (h0 k).le).eq_or_lt with e | hr0
        · rw [← e] at hr
          obtain ⟨h1, h2⟩ := low_way hD.legal hA h0 ha hr hl
          exact le_gompTop (.inl (.inr ⟨h1, a0, rfl⟩)) h2
        · have : Tendsto θ u (𝓝 (⟨(a0, r0), hr0⟩ : Gomp)) := tendsto_subtype_rng.mpr (ha.prodMk_nhds hr)
          exact absurd this (out_not_near (u := (u : Filter ℕ).map θ) ho _)
  · intro y hy
    obtain ⟨x, hx, hyx⟩ := lt_sSup_iff.mp hy
    rcases hx with (⟨c, hc, rfl⟩ | ⟨hR, a, rfl⟩) | ⟨hE, hx⟩
    · exact near_touch hD hA hc (EReal.coe_lt_coe_iff.mp hyx)
    · exact near_low hD.legal hA hR a (EReal.coe_lt_coe_iff.mp hyx)
    · obtain ⟨x', rfl, hx'⟩ : ∃ x' : ℝ, x = x' ∧ (((¬ ∃ c, BothAt D c) ∧ x' = 0) ∨ ∃ c, BothAt D c ∧ x' = split (foundAt D c) (runAt D c)) := by
        rcases hx with ⟨h, e⟩ | ⟨c, h, e⟩
        exacts [⟨0, e, .inl ⟨h, rfl⟩⟩, ⟨_, e, .inr ⟨c, h, rfl⟩⟩]
      exact near_entry hD hA hE hx' (EReal.coe_lt_coe_iff.mp hyx)

/-- **Theorem 16 (a)** of truncated.rst, the Gompertz with any shape, every window starting at the age 0 or later. Where no time explains every row, or one time is touched from both sides and no row is an exact failure, along members that leave every closed and
bounded set of the parameters (the rate above 0) the log-likelihood ends no higher than the best of the values of `gompValues`, and along some it tends to that; and there is a highest point exactly if some member is as good. -/
theorem gompertz_limits (hD : Data D) (hA : Aged D) (hN : NoTime D) :
    ((∀ θ : ℕ → Gomp, Tendsto θ atTop (cocompact Gomp) → limsup (fun k => (gompLine D (θ k).1.1 (θ k).1.2 : EReal)) atTop ≤ gompTop D) ∧
      ∃ θ : ℕ → Gomp, Tendsto θ atTop (cocompact Gomp) ∧ Tendsto (fun k => (gompLine D (θ k).1.1 (θ k).1.2 : EReal)) atTop (𝓝 (gompTop D))) ∧
    (GompHasBest D ↔ ∃ θ : Gomp, gompTop D ≤ (gompLine D θ.1.1 θ.1.2 : EReal)) := by
  have e := gomp_ends hD hA hN
  exact ⟨ends_sequences e, ends_best_iff (gomp_cont hD.legal hA) e⟩

/-- **Theorem 16 (b)** of truncated.rst: if no time explains every row, nor is one touched from both sides, and some unit without an upper limit failed at a known age, or was running at one after its entry and had failed by another, there is a
highest point. -/
theorem gompertz_best_of_open_row (hD : Data D) (hA : Aged D) (hN : firstEnd D < lastStart D) (h : ∃ i, (D i).r = ⊤ ∧ (D i).l < (D i).starts ∧ (D i).stops ≠ ⊤) : GompHasBest D := by
  obtain ⟨i, h1, h2, h3⟩ := h
  refine (gompertz_limits hD hA (.inl hN)).2.mpr ⟨⟨(0, 1), one_pos⟩, ?_⟩
  refine (sSup_le fun x hx => ?_ : gompTop D ≤ ⊥).trans bot_le
  rcases hx with (⟨c, hc, rfl⟩ | ⟨hR, a, rfl⟩) | ⟨hE, hx⟩
  · exact absurd hN (by rw [hc.1, hc.2.1]; exact lt_irrefl _)
  · exact absurd (hR i h1) h3
  · exact absurd (hE.1 i h2) h3

/-! ## Theorem 16 (c) -/

/-- A member of the smallest value's law is one of the Gompertz's. -/
lemma from_smallest (hD : ∀ i, (D i).Legal) (hA : Aged D) {a : ℝ} (ha : 0 < a) (b : ℝ) : ∃ θ : Gomp, gompLine D θ.1.1 θ.1.2 = smallest.lik D a b ∧ θ.1.1 = a :=
  ⟨⟨(a, a * exp b), by positivity⟩, (gomp_smallest hD hA ha b).symm, rfl⟩

/-- **Theorem 16 (c), Theorem 3** for the Gompertz. -/
theorem gompertz_window_one_time (hD : Data D) (hA : Aged D) {t : ℝ} (ht : Explains D t) (h : lastStart D < firstEnd D ∨ SomeKnown D) :
    ¬ GompHasBest D ∧ (SomeKnown D → ∀ M, ∃ θ : Gomp, M < gompLine D θ.1.1 θ.1.2) ∧
      (¬ SomeKnown D → (∀ θ : Gomp, gompLine D θ.1.1 θ.1.2 < 0) ∧ ∀ e > 0, ∃ θ : Gomp, -e < gompLine D θ.1.1 θ.1.2) := by
  have one : SomeKnown D → ∀ M, ∃ θ : Gomp, M < gompLine D θ.1.1 θ.1.2 := fun hk M => by
    obtain ⟨a, b, ha, hM⟩ := TruncatedOneTime.no_upper_limit Family.smallest.steep hD ht hk M
    obtain ⟨θ, e, -⟩ := from_smallest hD.legal hA ha b
    exact ⟨θ, e ▸ hM⟩
  have two : ¬ SomeKnown D → (∀ θ : Gomp, gompLine D θ.1.1 θ.1.2 < 0) ∧ ∀ e > 0, ∃ θ : Gomp, -e < gompLine D θ.1.1 θ.1.2 := fun hk => by
    refine ⟨fun θ => ?_, fun e he => ?_⟩
    · rw [← gomp_member_lik hD.legal hA _ θ.2]; exact member_neg hD hk _
    · obtain ⟨a, b, ha, hM⟩ := (TruncatedOneTime.near_zero_never_there Family.smallest.steep hD (h.resolve_right hk) hk).2 e he
      obtain ⟨θ, e', -⟩ := from_smallest hD.legal hA ha b
      exact ⟨θ, e' ▸ hM⟩
  refine ⟨?_, one, two⟩
  rintro ⟨θ, hb⟩
  by_cases hk : SomeKnown D
  · obtain ⟨θ', h'⟩ := one hk (gompLine D θ.1.1 θ.1.2)
    exact absurd (hb θ') (not_le.mpr h')
  · obtain ⟨h1, h2⟩ := two hk
    obtain ⟨θ', h'⟩ := h2 (-gompLine D θ.1.1 θ.1.2) (neg_pos.mpr (h1 θ))
    rw [neg_neg] at h'
    exact absurd (hb θ') (not_le.mpr h')

/-- With every row a side of the one window, a member's log-likelihood is `T` exactly if it gives the two sides the shares of the weights. -/
lemma member_top_iff {c : ℝ} {lw rw : EReal} (hT : Touch D c lw rw) (hf : ∀ i, Fills c lw rw (D i)) (M : Member) :
    M.lik D = split (endWeight D c) (startWeight D c) ↔ shareOf M c lw rw = endWeight D c / (endWeight D c + startWeight D c) := by
  obtain ⟨hu, hv⟩ := weights_pos hT
  have hw := shareOf_mem hT.before hT.after M
  constructor
  · intro h
    by_contra hne
    have h3 := (split_best hu hv hw.1 hw.2).2 hne
    rw [← member_of_fills hT hf M, h] at h3
    exact lt_irrefl _ h3
  · intro h
    have e1 : 1 - endWeight D c / (endWeight D c + startWeight D c) = startWeight D c / (endWeight D c + startWeight D c) := by
      have : endWeight D c + startWeight D c ≠ 0 := by positivity
      field_simp; ring
    rw [member_of_fills hT hf M, h, e1]; rfl

/-- From the age 0 on the chances of the member are those of the Gompertz, all times one number. -/
lemma member_chance_gomp (shape : ℝ) {rate : ℝ} (hr : 0 < rate) {p q : EReal} (hp : 0 ≤ p) (hq : 0 ≤ q) :
    (gomp_member shape hr).chance p q = exp (-rate) * (gompUpTo shape rate q - gompUpTo shape rate p) := by
  have key : ∀ e : EReal, 0 ≤ e → 1 - (gomp_member shape hr).upTo e = exp (-rate) * (1 - gompUpTo shape rate e) := fun e he => by
    induction e with
    | bot => exact absurd he (by simp)
    | top => rw [(gomp_member shape hr).top]; simp
    | coe y =>
      change 1 - (1 - exp (-lineHaz shape rate y)) = _
      rw [lineHaz, if_neg (not_lt.mpr (EReal.coe_nonneg.mp he)), gompUpTo_coe, gompSurv, sub_sub_cancel, sub_sub_cancel, ← exp_add]; congr 1; ring
  have := key p hp; have := key q hq
  unfold Member.chance; linarith

/-- Two ages at which a member of the smallest value's law is at the top. -/
lemma smallest_tops (hA : Aged D) {c : ℝ} {lw rw : EReal} (hT : Touch D c lw rw) (hf : ∀ i, Fills c lw rw (D i)) : ∃ A, ∀ a, A < a → 0 < a → ∃ θ : Gomp, θ.1.1 = a ∧ gompLine D θ.1.1 θ.1.2 = split (endWeight D c) (startWeight D c) := by
  have hD := hT.data
  obtain ⟨hu, hv⟩ := weights_pos hT
  obtain ⟨A, hA'⟩ := touch_curve smallest hT hf
  refine ⟨A, fun a h1 h2 => ?_⟩
  obtain ⟨b, hb⟩ := hA' a h1
  obtain ⟨θ, e', e2⟩ := from_smallest hD.legal hA h2 b
  refine ⟨θ, e2, ?_⟩
  rw [e']
  refine le_antisymm (touch_le smallest hT h2 b) (le_of_forall_pos_lt_add fun e he => ?_)
  obtain ⟨a', b', ha', h⟩ := touch_near Family.smallest.steep hD hT.known hT.explains hu hv he
  exact sub_lt_iff_lt_add.mp (h.trans_le (hb.2 a' b' ha'))

/-- **Theorem 16 (c), Theorem 4** for the Gompertz: `T` is the highest that any member gets; there is a highest point exactly if every row fills a side of the one window; the highest points are then the members that give the two sides the
shares of the weights, and there is more than one. -/
theorem gompertz_window_touch (hA : Aged D) {c : ℝ} {lw rw : EReal} (hT : Touch D c lw rw) :
    (∀ θ : Gomp, gompLine D θ.1.1 θ.1.2 ≤ split (endWeight D c) (startWeight D c)) ∧ ((¬ ∀ i, Fills c lw rw (D i)) → ¬ GompHasBest D) ∧
    ((∀ i, Fills c lw rw (D i)) →
      (∀ θ : Gomp, (∀ θ' : Gomp, gompLine D θ'.1.1 θ'.1.2 ≤ gompLine D θ.1.1 θ.1.2) ↔
        (gompUpTo θ.1.1 θ.1.2 c - gompUpTo θ.1.1 θ.1.2 lw) / (gompUpTo θ.1.1 θ.1.2 rw - gompUpTo θ.1.1 θ.1.2 lw) = endWeight D c / (endWeight D c + startWeight D c)) ∧
      ∃ θ θ' : Gomp, θ ≠ θ' ∧ (∀ θ₁ : Gomp, gompLine D θ₁.1.1 θ₁.1.2 ≤ gompLine D θ.1.1 θ.1.2) ∧ ∀ θ₁ : Gomp, gompLine D θ₁.1.1 θ₁.1.2 ≤ gompLine D θ'.1.1 θ'.1.2) := by
  have hD := hT.data
  have top : ∀ θ : Gomp, gompLine D θ.1.1 θ.1.2 ≤ split (endWeight D c) (startWeight D c) := fun θ => by
    rw [← gomp_member_lik hD.legal hA _ θ.2]; exact member_touch_le hT _
  obtain ⟨hu, hv⟩ := weights_pos hT
  have near : ∀ e > 0, ∃ θ : Gomp, split (endWeight D c) (startWeight D c) - e < gompLine D θ.1.1 θ.1.2 := fun e he => by
    obtain ⟨a, b, ha, h⟩ := touch_near Family.smallest.steep hD hT.known hT.explains hu hv he
    obtain ⟨θ, e', -⟩ := from_smallest hD.legal hA ha b
    exact ⟨θ, e' ▸ h⟩
  refine ⟨top, fun hf => ?_, fun hf => ?_⟩
  · rintro ⟨θ, hb⟩
    have lt := member_touch_lt hT hf (gomp_member θ.1.1 θ.2)
    rw [gomp_member_lik hD.legal hA _ θ.2] at lt
    obtain ⟨θ', h'⟩ := near _ (sub_pos.mpr lt)
    rw [sub_sub_cancel] at h'
    exact absurd (hb θ') (not_le.mpr h')
  · have best : ∀ θ : Gomp, (∀ θ' : Gomp, gompLine D θ'.1.1 θ'.1.2 ≤ gompLine D θ.1.1 θ.1.2) ↔ gompLine D θ.1.1 θ.1.2 = split (endWeight D c) (startWeight D c) := fun θ => by
      refine ⟨fun hb => ?_, fun e θ' => (top θ').trans e.ge⟩
      by_contra hne
      obtain ⟨θ', h'⟩ := near _ (sub_pos.mpr (lt_of_le_of_ne (top θ) hne))
      rw [sub_sub_cancel] at h'
      exact absurd (hb θ') (not_le.mpr h')
    refine ⟨fun θ => ?_, ?_⟩
    · obtain ⟨i⟩ := hD.nonempty
      have l0 : 0 ≤ lw := (hf i).1 ▸ hA i
      have c0 : 0 ≤ (c : EReal) := l0.trans hT.before.le
      rw [best, ← gomp_member_lik hD.legal hA _ θ.2, member_top_iff hT hf, shareOf, member_chance_gomp _ θ.2 l0 c0, member_chance_gomp _ θ.2 l0 (c0.trans hT.after.le), mul_div_mul_left _ _ (exp_pos _).ne']
    · obtain ⟨A, mk⟩ := smallest_tops hA hT hf
      obtain ⟨θ, h1, h2⟩ := mk (max A 0 + 1) (by linarith [le_max_left A 0]) (by linarith [le_max_right A 0])
      obtain ⟨θ', h1', h2'⟩ := mk (max A 0 + 2) (by linarith [le_max_left A 0]) (by linarith [le_max_right A 0])
      refine ⟨θ, θ', fun e => ?_, (best θ).mpr h2, (best θ').mpr h2'⟩
      rw [e, h1'] at h1; linarith

end Surpyval.TruncatedGompertz

#print axioms Surpyval.TruncatedGompertz.gompertz_limits
#print axioms Surpyval.TruncatedGompertz.gompertz_best_of_open_row
#print axioms Surpyval.TruncatedGompertz.gompertz_window_one_time
#print axioms Surpyval.TruncatedGompertz.gompertz_window_touch
