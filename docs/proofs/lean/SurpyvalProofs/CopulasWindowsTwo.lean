import SurpyvalProofs.CopulasWindows
import SurpyvalProofs.CopulasFrankTwo

/-!
# Theorem 1 with windows, for the families with two ends, and the share of a window

`docs/proofs/copulas.rst`: the last sentence of *Truncation* after Theorem 1, for the Gaussian and the
Frank of two series, and *The share of a window that a row is*.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasWindowsTwo

/-! ## The Gaussian -/

section Gaussian

open CopulasGauss

/-- A row of two series with a window for each. -/
structure WRow where
  row : CopulasGauss.Row
  l : EReal
  r : EReal
  l' : EReal
  r' : EReal

def WRow.Legal (q : WRow) : Prop := q.row.Legal ∧ q.l < q.r ∧ q.l' < q.r'

/-- The log-likelihood: the mass of the windows divides. -/
noncomputable def gLik (rows : List WRow) (s : ℝ) : ℝ :=
  (rows.map fun q => q.row.n * Real.log (like s q.row.one q.row.two
    / like s (.range q.l q.r) (.range q.l' q.r'))).sum

noncomputable def gMass (rows : List WRow) (s : ℝ) : ℝ :=
  (rows.map fun q => q.row.n * Real.log (like s (.range q.l q.r) (.range q.l' q.r'))).sum

lemma gLik_eq {rows : List WRow} (h : ∀ q ∈ rows, q.Legal) {s : ℝ} (hs : s ∈ Ioo (-1 : ℝ) 1) :
    gLik rows s = CopulasGauss.logLik (rows.map WRow.row) s - gMass rows s := by
  induction rows with
  | nil => simp [gLik, gMass, CopulasGauss.logLik]
  | cons q rows ih =>
    have := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    obtain ⟨⟨g1, g2, -⟩, w1, w2⟩ := h q List.mem_cons_self
    simp only [gLik, gMass, CopulasGauss.logLik, List.map_cons, List.sum_cons] at this ⊢
    rw [this, Real.log_div (like_pos hs g1 g2).ne'
      (like_pos (s := .range q.l q.r) (t := .range q.l' q.r') hs w1 w2).ne']
    ring

/-- Two ranges share an interval of positive length. -/
def Share (l r l' r' : EReal) : Prop := max l l' < min r r'

lemma mass_end {l r l' r' : EReal} (h' : l' < r') (hs : Share l r l' r') :
    ∃ L > 0, Tendsto (fun s => like s (.range l r) (.range l' r')) (𝓝[<] 1) (𝓝 L) := by
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hs
  obtain ⟨y, h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h2
  have hxy : x < y := EReal.coe_lt_coe_iff.mp h3
  have a1 := (le_max_left l l').trans h1.le
  have a2 := (le_max_right l l').trans h1.le
  have b1 := h4.le.trans (min_le_left r r')
  have b2 := h4.le.trans (min_le_right r r')
  exact ⟨_, div_pos (room_pos hxy a1 b1 a2 b2) allArea_pos, (room_limit l r l' r' h').div_const allArea⟩

lemma gMass_end {rows : List WRow} (h : ∀ q ∈ rows, q.Legal) (hw : ∀ q ∈ rows, Share q.l q.r q.l' q.r') :
    ∃ c, Tendsto (gMass rows) (𝓝[<] 1) (𝓝 c) := by
  induction rows with
  | nil => exact ⟨0, by
      have : gMass [] = fun _ => 0 := by funext s; simp [gMass]
      rw [this]; exact tendsto_const_nhds⟩
  | cons q rows ih =>
    obtain ⟨c, hc⟩ := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
      fun x hx => hw x (List.mem_cons_of_mem _ hx)
    obtain ⟨L, L0, t⟩ := mass_end (h q List.mem_cons_self).2.2 (hw q List.mem_cons_self)
    exact ⟨_, ((t.log L0.ne').const_mul q.row.n).add hc |>.congr fun s => by simp [gMass]⟩

/-- Towards `u = v`: some row is ruled out, and the windows of every row share an interval. -/
lemma g_down {rows : List WRow} (h : ∀ q ∈ rows, q.Legal) (hw : ∀ q ∈ rows, Share q.l q.r q.l' q.r')
    (ho : ∃ q ∈ rows, Out q.row.one q.row.two) : Tendsto (gLik rows) (𝓝[<] 1) atBot := by
  have legal : ∀ x ∈ rows.map WRow.row, x.Legal := by
    intro x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    exact (h q hq).1
  obtain ⟨B, t, e⟩ := gauss_end legal
  obtain ⟨q, hq, oq⟩ := ho
  rw [e.1 ⟨q.row, List.mem_map.mpr ⟨q, hq, rfl⟩, oq⟩, EReal.tendsto_coe_nhds_bot_iff] at t
  obtain ⟨c, hc⟩ := gMass_end h hw
  refine (t.atBot_add hc.neg).congr' ?_
  filter_upwards [near_one'] with s hs
  rw [gLik_eq h hs]; ring

/-- The second series turned, its window too. -/
noncomputable def WRow.turn (q : WRow) : WRow := ⟨q.row.turn, q.l, q.r, -q.r', -q.l'⟩

lemma WRow.turn_legal {q : WRow} (h : q.Legal) : q.turn.Legal :=
  ⟨CopulasGauss.Row.turn_legal h.1, h.2.1, EReal.neg_lt_neg_iff.mpr h.2.2⟩

lemma gLik_turn {rows : List WRow} (h : ∀ q ∈ rows, q.Legal) {s : ℝ} (hs : s ∈ Ioo (-1 : ℝ) 1) :
    gLik rows (-s) = gLik (rows.map WRow.turn) s := by
  simp only [gLik, List.map_map]
  congr 1
  refine List.map_congr_left fun q hq => ?_
  obtain ⟨⟨g1, g2, -⟩, w1, w2⟩ := h q hq
  have e := like_turn (s := .range q.l q.r) (t := .range q.l' q.r') hs w1 w2
  simp only [Function.comp, WRow.turn, CopulasGauss.Row.turn]
  rw [like_turn hs g1 g2, e]
  rfl

/-- **Theorem 1, truncation**, of copulas.rst, for the Gaussian of two series: at each end some row is
ruled out and the ranges of every window share an interval of positive length, at the end `u + v = 1`
with one series turned. Then there is a best answer. -/
theorem gauss_windows_best {rows : List WRow} (h : ∀ q ∈ rows, q.Legal)
    (w1 : ∀ q ∈ rows, Share q.l q.r q.l' q.r') (w2 : ∀ q ∈ rows, Share q.l q.r (-q.r') (-q.l'))
    (o1 : ∃ q ∈ rows, Out q.row.one q.row.two) (o2 : ∃ q ∈ rows, Out q.row.one q.row.two.turn) :
    ∃ r ∈ Ioo (-1 : ℝ) 1, ∀ s ∈ Ioo (-1 : ℝ) 1, gLik rows s ≤ gLik rows r := by
  have h' : ∀ q ∈ rows.map WRow.turn, q.Legal := by
    intro x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    exact WRow.turn_legal (h q hq)
  have t1 := g_down h w1 o1
  have t2 := g_down h' (fun x hx => by
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    exact w2 q hq) (by
    obtain ⟨q, hq, oq⟩ := o2
    exact ⟨q.turn, List.mem_map.mpr ⟨q, hq, rfl⟩, oq⟩)
  have neg : Tendsto (fun s : ℝ => -s) (𝓝[>] (-1)) (𝓝[<] 1) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have : Tendsto (fun s : ℝ => -s) (𝓝 (-1)) (𝓝 1) := by
        simpa using (continuous_neg (G := ℝ)).tendsto (-1)
      exact this.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with s hs
      have : -1 < s := hs
      show -s < 1
      linarith
  have t2' : Tendsto (gLik rows) (𝓝[>] (-1)) atBot := by
    refine (t2.comp neg).congr' ?_
    filter_upwards [Ioo_mem_nhdsGT (show (-1 : ℝ) < 1 by norm_num)] with s hs
    have := gLik_turn h (s := -s) ⟨by linarith [hs.2], by linarith [hs.1]⟩
    simp only [Function.comp]
    rw [← this, neg_neg]
  have cont : ContinuousOn (gLik rows) (Ioo (-1) 1) := by
    intro s hs
    refine ContinuousAt.continuousWithinAt ?_
    exact tendsto_list_sum rows fun q hq => by
      obtain ⟨⟨g1, g2, -⟩, v1, v2⟩ := h q hq
      have p1 := like_pos hs g1 g2
      have p2 := like_pos (s := .range q.l q.r) (t := .range q.l' q.r') hs v1 v2
      have c2 := like_cont hs (s := .range q.l q.r) (t := .range q.l' q.r') v2
      exact (((like_cont hs g2).div c2 p2.ne').log (div_pos p1 p2).ne').const_mul q.row.n
  have key := CopulasTwoEnds.two_ends cont (l₁ := 𝓝[>] (-1 : ℝ)) (l₂ := 𝓝[<] (1 : ℝ))
    (le_principal_iff.mpr (Ioo_mem_nhdsGT (by norm_num))) (le_principal_iff.mpr (Ioo_mem_nhdsLT (by norm_num)))
    CopulasTwoEnds.cover_stretch (EReal.tendsto_coe_nhds_bot_iff.mpr t2') (EReal.tendsto_coe_nhds_bot_iff.mpr t1)
  exact key.mpr ⟨0, ⟨by norm_num, by norm_num⟩, by simp⟩

end Gaussian

/-! ## The families with a generator, towards their end -/

section Frank

open CopulasRows CopulasFrankTwo CopulasWindows
open CopulasAMH (Side)

/-- Some row is ruled out and every window has room: the log-likelihood falls without bound. -/
lemma windows_down {G : ℝ → Gen} {γ : ℝ → ℝ} (hG : Runs G γ) {rows : List CopulasWindows.WRow}
    (h : ∀ r ∈ rows, r.Legal) (ho : ∃ r ∈ rows, ∀ p, ¬r.row.told.Can p) (hw : ∀ r ∈ rows, Room r.windows) :
    Tendsto (fun θ => wLik rows (G θ)) atTop atBot := by
  have mass : ∃ c, Tendsto (fun θ => massLik rows (G θ)) atTop (𝓝 c) := by
    clear ho
    induction rows with
    | nil => exact ⟨0, by simp [massLik]⟩
    | cons r rows ih =>
      obtain ⟨c, hc⟩ := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
        fun q hq => hw q (List.mem_cons_of_mem _ hq)
      have hr := h r List.mem_cons_self
      have l := (ranges_limit hG r.windows hr.2).log (shared_pos hr.2 (hw r List.mem_cons_self)).ne'
      refine ⟨_, ((l.const_mul r.row.n).add hc).congr fun θ => ?_⟩
      simp only [massLik, List.map_cons, List.sum_cons]
  obtain ⟨c, hc⟩ := mass
  have d := ruled_out hG (inner_legal h) (by
    obtain ⟨r, hr, hr'⟩ := ho
    exact ⟨r.row, List.mem_map.mpr ⟨r, hr, rfl⟩, hr'⟩)
  refine (d.atBot_add hc.neg).congr' ?_
  filter_upwards [hG.good] with θ g
  rw [wLik_eq h g]; ring

/-- A row of two series with a window for each, as ranges of probabilities. -/
structure FRow where
  pair : Pair
  a : ℝ × ℝ
  b : ℝ × ℝ

def FRow.Legal (q : FRow) : Prop :=
  q.pair.Legal ∧ (Side.range q.a.1 q.a.2).Legal ∧ (Side.range q.b.1 q.b.2).Legal

/-- The log-likelihood of the Frank at any `θ`. -/
noncomputable def fLik (rows : List FRow) (t : ℝ) : ℝ :=
  (rows.map fun q => q.pair.n * Real.log (like t q.pair.one q.pair.two
    / like t (.range q.a.1 q.a.2) (.range q.b.1 q.b.2))).sum

/-- The rows as they are seen towards `u = v`, and towards `u + v = 1`. -/
def fAhead (q : FRow) : CopulasWindows.WRow := ⟨⟨told q.pair.one q.pair.two, q.pair.n⟩, [q.a, q.b]⟩
def fBack (q : FRow) : CopulasWindows.WRow :=
  ⟨⟨told q.pair.one (turn q.pair.two), q.pair.n⟩, [q.a, (1 - q.b.2, 1 - q.b.1)]⟩

lemma fAhead_legal {q : FRow} (h : q.Legal) : (fAhead q).Legal :=
  ⟨⟨told_legal h.1.1 h.1.2.1, h.1.2.2⟩, (told_legal (s := .range q.a.1 q.a.2) (q := .range q.b.1 q.b.2)
    h.2.1 h.2.2).2⟩

lemma fBack_legal {q : FRow} (h : q.Legal) : (fBack q).Legal :=
  ⟨⟨told_legal h.1.1 (turn_legal h.1.2.1), h.1.2.2⟩, (told_legal (s := .range q.a.1 q.a.2)
    (q := turn (.range q.b.1 q.b.2)) h.2.1 (turn_legal h.2.2)).2⟩

lemma fLik_ahead {rows : List FRow} (h : ∀ q ∈ rows, q.Legal) {t : ℝ} (ht : 0 ≤ t) :
    fLik rows t = wLik (rows.map fAhead) (frankAll t) := by
  simp only [fLik, wLik, List.map_map]
  congr 1
  refine List.map_congr_left fun q hq => ?_
  obtain ⟨⟨g1, g2, -⟩, v1, v2⟩ := h q hq
  simp only [Function.comp, fAhead]
  rw [like_right ht g1 g2, like_right ht v1 v2]; rfl

lemma fLik_back {rows : List FRow} (h : ∀ q ∈ rows, q.Legal) {t : ℝ} (ht : 0 ≤ t) :
    fLik rows (-t) = wLik (rows.map fBack) (frankAll t) := by
  simp only [fLik, wLik, List.map_map]
  congr 1
  refine List.map_congr_left fun q hq => ?_
  obtain ⟨⟨g1, g2, -⟩, v1, v2⟩ := h q hq
  simp only [Function.comp, fBack]
  rw [like_turned ht g1 g2, like_turned ht v1 v2, like_right ht g1 (turn_legal g2),
    like_right ht v1 (turn_legal v2)]; rfl

/-- **Theorem 1, truncation**, of copulas.rst, for the Frank of two series over all `θ`: at each end some
row is ruled out and the ranges of every window have room, at the end below 0 with one series turned.
Then there is a best answer. -/
theorem frank_windows_best {rows : List FRow} (h : ∀ q ∈ rows, q.Legal)
    (w1 : ∀ q ∈ rows, Room [q.a, q.b]) (w2 : ∀ q ∈ rows, Room [q.a, (1 - q.b.2, 1 - q.b.1)])
    (o1 : ∃ q ∈ rows, ∀ p, ¬(told q.pair.one q.pair.two).Can p)
    (o2 : ∃ q ∈ rows, ∀ p, ¬(told q.pair.one (turn q.pair.two)).Can p) :
    ∃ t, ∀ s, fLik rows s ≤ fLik rows t := by
  have l1 : ∀ x ∈ rows.map fAhead, x.Legal := by
    intro x hx; obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx; exact fAhead_legal (h q hq)
  have l2 : ∀ x ∈ rows.map fBack, x.Legal := by
    intro x hx; obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx; exact fBack_legal (h q hq)
  have t1 := windows_down frank_family.runs l1 (by
    obtain ⟨q, hq, o⟩ := o1; exact ⟨_, List.mem_map.mpr ⟨q, hq, rfl⟩, o⟩) (by
    intro x hx; obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx; exact w1 q hq)
  have t2 := windows_down frank_family.runs l2 (by
    obtain ⟨q, hq, o⟩ := o2; exact ⟨_, List.mem_map.mpr ⟨q, hq, rfl⟩, o⟩) (by
    intro x hx; obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx; exact w2 q hq)
  have t1' : Tendsto (fLik rows) atTop atBot := t1.congr' (by
    filter_upwards [eventually_ge_atTop 0] with t ht; rw [fLik_ahead h ht])
  have t2' : Tendsto (fLik rows) atBot atBot := by
    refine (t2.comp tendsto_neg_atBot_atTop).congr' ?_
    filter_upwards [eventually_le_atBot 0] with t ht
    have := fLik_back h (t := -t) (by linarith)
    simp only [Function.comp]
    rw [← this, neg_neg]
  -- continuous, row by row
  have cont : Continuous (fLik rows) := by
    have pos : ∀ {s q : Side} (_ : s.Legal) (_ : q.Legal) (t : ℝ), 0 < like t s q := by
      intro s q hs hq t
      rcases le_total 0 t with ht | ht
      · rw [like_right ht hs hq]; exact (frank_family.good t ht).like_pos (told_legal hs hq)
      · have e := like_turned (t := -t) (by linarith) hs hq
        rw [neg_neg] at e
        rw [e, like_right (by linarith) hs (turn_legal hq)]
        exact (frank_family.good (-t) (by simp only [mem_Ici]; linarith)).like_pos (told_legal hs (turn_legal hq))
    have one : ∀ {s q : Side} (_ : s.Legal) (_ : q.Legal), Continuous fun t => Real.log (like t s q) := by
      intro s q hs hq
      have := pairLik_cont (rows := [⟨s, q, 1⟩]) fun r hr => by
        rw [List.mem_singleton.mp hr]; exact ⟨hs, hq, one_pos⟩
      refine this.congr fun t => ?_
      simp [pairLik]
    have e : fLik rows = fun t => (rows.map fun q => q.pair.n * (Real.log (like t q.pair.one q.pair.two)
        - Real.log (like t (.range q.a.1 q.a.2) (.range q.b.1 q.b.2)))).sum := by
      funext t
      simp only [fLik]
      congr 1
      refine List.map_congr_left fun q hq => ?_
      obtain ⟨⟨g1, g2, -⟩, v1, v2⟩ := h q hq
      rw [Real.log_div (pos g1 g2 t).ne' (pos v1 v2 t).ne']
    rw [e]
    refine continuous_list_sum rows fun q hq => ?_
    obtain ⟨⟨g1, g2, -⟩, v1, v2⟩ := h q hq
    exact continuous_const.mul ((one g1 g2).sub (one v1 v2))
  have key := CopulasTwoEnds.two_ends (I := univ) cont.continuousOn (by simp) (by simp)
    CopulasTwoEnds.cover_line (EReal.tendsto_coe_nhds_bot_iff.mpr t2') (EReal.tendsto_coe_nhds_bot_iff.mpr t1')
  obtain ⟨t, -, ht⟩ := key.mpr ⟨0, mem_univ _, by simp⟩
  exact ⟨t, fun s => ht s (mem_univ s)⟩

end Frank

/-! ## The share of a window that a row is -/

/-- **The share of a window that a row is**, of copulas.rst: with `B` the length of what the row says of a
series and `W` that of its window, the log-likelihood `log (∫_B g / ∫_W h)` is that of the two means plus
`log (B / W)`, which does not depend on the parameters `θ`. -/
theorem share_of_window {Θ : Type*} {g h : Θ → ℝ} (hg : ∀ θ, 0 < g θ) (hh : ∀ θ, 0 < h θ) {B W : ℝ}
    (hB : 0 < B) (hW : 0 < W) (θ : Θ) :
    Real.log (g θ / h θ) = Real.log ((B⁻¹ * g θ) / (W⁻¹ * h θ)) + Real.log (B / W) := by
  have := hg θ
  have := hh θ
  rw [← Real.log_mul (by positivity) (by positivity)]
  congr 1; field_simp

end Surpyval.CopulasWindowsTwo

#print axioms Surpyval.CopulasWindowsTwo.gauss_windows_best
#print axioms Surpyval.CopulasWindowsTwo.frank_windows_best
#print axioms Surpyval.CopulasWindowsTwo.share_of_window
