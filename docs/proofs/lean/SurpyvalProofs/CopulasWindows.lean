import SurpyvalProofs.CopulasBest
import SurpyvalProofs.CopulasGaussBest

/-!
# Theorem 1 with windows, and case (c) for the Gaussian

`docs/proofs/copulas.rst`: the paragraph *Truncation* after Theorem 1, for the families of
`CopulasBest.lean` and for the Gaussian of two series, and Theorem 1 (c) for the Gaussian.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasWindows

/-! ## The families with a generator -/

section Generator

open CopulasRows

/-- A row with a window for each series (0 to 1 where there is none). -/
structure WRow where
  row : CopulasRows.Row
  windows : List (ℝ × ℝ)

def WRow.Legal (r : WRow) : Prop := r.row.Legal ∧ CopulasRows.Legal r.windows

/-- The log-likelihood: the mass of a row's windows divides its likelihood. -/
noncomputable def wLik (rows : List WRow) (G : Gen) : ℝ :=
  (rows.map fun r => r.row.n * Real.log (G.like r.row.told / G.like ⟨[], r.windows⟩)).sum

/-- The logs of the masses, by weight. -/
noncomputable def massLik (rows : List WRow) (G : Gen) : ℝ :=
  (rows.map fun r => r.row.n * Real.log (G.like ⟨[], r.windows⟩)).sum

variable {G : ℝ → Gen} {γ : ℝ → ℝ} {t0 : ℝ}

lemma window_legal {r : WRow} (h : r.Legal) : (⟨[], r.windows⟩ : Says).Legal := ⟨by simp, h.2⟩

lemma wLik_eq {rows : List WRow} (h : ∀ r ∈ rows, r.Legal) {g : Gen} (hg : g.Good) :
    wLik rows g = CopulasRows.logLik (rows.map WRow.row) g - massLik rows g := by
  induction rows with
  | nil => simp [wLik, CopulasRows.logLik, massLik]
  | cons r rows ih =>
    have := ih fun q hq => h q (List.mem_cons_of_mem _ hq)
    have hr := h r List.mem_cons_self
    simp only [wLik, CopulasRows.logLik, massLik, List.map_cons, List.sum_cons] at this ⊢
    rw [this, Real.log_div (hg.like_pos hr.1.1).ne' (hg.like_pos (window_legal hr)).ne']
    ring

lemma sum_le_zero {l : List ℝ} (h : ∀ x ∈ l, x ≤ 0) : l.sum ≤ 0 := by
  induction l with
  | nil => simp
  | cons x l ih =>
    have := h x List.mem_cons_self
    have := ih fun y hy => h y (List.mem_cons_of_mem _ hy)
    rw [List.sum_cons]; linarith

lemma massLik_nonpos {rows : List WRow} (h : ∀ r ∈ rows, r.Legal) {g : Gen} (hg : g.Good) :
    massLik rows g ≤ 0 := by
  refine sum_le_zero fun x hx => ?_
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
  have hl := h r hr
  refine mul_nonpos_of_nonneg_of_nonpos hl.1.2.le (Real.log_nonpos
    (hg.like_pos (window_legal hl)).le ?_)
  simpa [Gen.like] using hg.rng_le_one hl.2 le_rfl

lemma inner_legal {rows : List WRow} (h : ∀ r ∈ rows, r.Legal) :
    ∀ r ∈ rows.map WRow.row, r.Legal := by
  intro x hx
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
  exact (h r hr).1

/-- **Theorem 1, truncation**, of copulas.rst: no row is ruled out and `S > 0`. With any windows the
log-likelihood still has no bound. -/
theorem windows_up (hG : Runs G γ) {rows : List WRow} (h : ∀ r ∈ rows, r.Legal)
    (hc : ∀ r ∈ rows, ∃ p, r.row.told.Can p) (hS : 0 < CopulasRows.powerSum (rows.map WRow.row)) :
    Tendsto (fun θ => wLik rows (G θ)) atTop atTop := by
  refine tendsto_atTop_mono' atTop ?_ (power_up hG (inner_legal h) (fun x hx => ?_) hS)
  · filter_upwards [hG.good] with θ g
    rw [wLik_eq h g]; linarith [massLik_nonpos h g]
  · obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx
    exact hc r hr

/-- **Theorem 1, truncation**, of copulas.rst, for one end: then there is no best answer. -/
theorem windows_none (hG : Family G γ t0) {rows : List WRow} (h : ∀ r ∈ rows, r.Legal)
    (hc : ∀ r ∈ rows, ∃ p, r.row.told.Can p) (hS : 0 < CopulasRows.powerSum (rows.map WRow.row)) :
    ¬∃ t ∈ Ici t0, ∀ s ∈ Ici t0, wLik rows (G s) ≤ wLik rows (G t) :=
  none_of_rising (windows_up hG.runs h hc hS)

/-- **Theorem 1, truncation**, of copulas.rst: some row is ruled out, and the windows of every row
share an interval of positive length. There is a best answer. -/
theorem windows_best (hG : Family G γ t0) {rows : List WRow} (h : ∀ r ∈ rows, r.Legal)
    (ho : ∃ r ∈ rows, ∀ p, ¬r.row.told.Can p) (hw : ∀ r ∈ rows, Room r.windows) :
    ∃ t ∈ Ici t0, ∀ s ∈ Ici t0, wLik rows (G s) ≤ wLik rows (G t) := by
  -- the masses tend to numbers above 0
  have mass : ∃ c, Tendsto (fun θ => massLik rows (G θ)) atTop (𝓝 c) := by
    clear ho
    induction rows with
    | nil => exact ⟨0, by simp [massLik]⟩
    | cons r rows ih =>
      obtain ⟨c, hc⟩ := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
        fun q hq => hw q (List.mem_cons_of_mem _ hq)
      have hr := h r List.mem_cons_self
      have l := (ranges_limit hG.runs r.windows hr.2).log
        (shared_pos hr.2 (hw r List.mem_cons_self)).ne'
      refine ⟨_, ((l.const_mul r.row.n).add hc).congr fun θ => ?_⟩
      simp only [massLik, List.map_cons, List.sum_cons]
  obtain ⟨c, hc⟩ := mass
  have down : Tendsto (fun θ => wLik rows (G θ)) atTop atBot := by
    have d := ruled_out hG.runs (inner_legal h) (by
      obtain ⟨r, hr, hr'⟩ := ho
      exact ⟨r.row, List.mem_map.mpr ⟨r, hr, rfl⟩, hr'⟩)
    refine (d.atBot_add hc.neg).congr' ?_
    filter_upwards [hG.runs.good] with θ g
    rw [wLik_eq h g]; ring
  refine best_of_falling (fun θ hθ => ?_) down
  have m := hG.moves θ hθ
  have g0 := hG.good θ hθ
  exact tendsto_list_sum rows fun r hr => (((m.like (h r hr).1.1).div (m.like (window_legal (h r hr)))
    (g0.like_pos (window_legal (h r hr))).ne').log (div_pos (g0.like_pos (h r hr).1.1)
    (g0.like_pos (window_legal (h r hr)))).ne').const_mul r.row.n

end Generator

/-! ## The Gaussian, case (c) -/

section Gaussian

open CopulasGauss CopulasPeaks

/-- The kinds of row of Theorem 1 (c), in scores, each with the limit of its likelihood. -/
inductive Below : Score → Score → ℝ → Prop
  | first (x : ℝ) (a b : EReal) : a < x → (x : EReal) < b → ¬(a = ⊥ ∧ b = ⊤) →
      Below (.at x) (.range a b) 1
  | second (x : ℝ) (a b : EReal) : a < x → (x : EReal) < b → ¬(a = ⊥ ∧ b = ⊤) →
      Below (.range a b) (.at x) 1
  | low (b d : EReal) : b ≠ ⊤ → d ≠ ⊤ →
      Below (.range ⊥ b) (.range ⊥ d) (areaE (min b d) / allArea)
  | high (a c : EReal) : a ≠ ⊥ → c ≠ ⊥ →
      Below (.range a ⊤) (.range c ⊤) ((allArea - areaE (max a c)) / allArea)

lemma cond_lt_one {r x : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {a b : EReal} (hab : a < b)
    (h : ¬(a = ⊥ ∧ b = ⊤)) : cond r x a b < 1 := by
  have s := std_strictMono (m := r * x) (CopulasGauss.spread_pos hr)
  rw [CopulasGauss.cond, normalChance, div_lt_one allArea_pos]
  have h1 := areaE_nonneg (std (r * x) (CopulasGauss.spread r) a)
  have h2 := areaE_le (std (r * x) (CopulasGauss.spread r) b)
  by_cases ha : a = ⊥
  · have hb : b < ⊤ := lt_top_iff_ne_top.mpr fun hb => h ⟨ha, hb⟩
    have := areaE_strictMono (s hb)
    simp only [std_top, areaE_top] at this
    linarith
  · have := areaE_strictMono (s (bot_lt_iff_ne_bot.mpr ha))
    simp only [std_bot, areaE_bot] at this
    linarith

/-- A row seen in no series is less likely than its first range alone, if the second says
something. -/
lemma ranges_lt {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {a b c d : EReal} (hab : a < b) (hcd : c < d)
    (h : ¬(c = ⊥ ∧ d = ⊤)) :
    like r (.range a b) (.range c d) < (areaE b - areaE a) / allArea := by
  rw [← stretch_integral a b hab.le]
  refine div_lt_div_of_pos_right ?_ allArea_pos
  have i1 : Integrable fun x => inside a b x * bell x := by
    refine integrable_bell.mono' ((measurable_inside a b).mul
      continuous_bell.measurable).aestronglyMeasurable (Eventually.of_forall fun z => ?_)
    have p := (bell_pos z).le
    rw [Real.norm_of_nonneg (mul_nonneg (inside_nonneg _ _ _) p)]
    exact mul_le_of_le_one_left p (inside_le _ _ _)
  have i2 := under_integrable hr a b c d hcd
  rw [← sub_pos, ← integral_sub i1 i2]
  have nn : ∀ x, 0 ≤ inside a b x * bell x - inside a b x * bell x * cond r x c d := fun x => by
    have p := mul_nonneg (inside_nonneg a b x) (bell_pos x).le
    nlinarith [cond_le_one (r := r) (x := x) c d]
  rw [integral_pos_iff_support_of_nonneg nn (i1.sub i2)]
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hab
  obtain ⟨y, h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h2
  have h3 : x < y := EReal.coe_lt_coe_iff.mp h3
  refine lt_of_lt_of_le ?_ (measure_mono (s := Ioo x y) fun z hz => ?_)
  · rw [Real.volume_Ioo]; exact ENNReal.ofReal_pos.mpr (by linarith)
  · have e1 : inside a b z = 1 := by
      unfold inside
      exact ite_eq_left ⟨h1.trans (EReal.coe_lt_coe_iff.mpr hz.1),
        (EReal.coe_lt_coe_iff.mpr hz.2).trans h4⟩
    have c1 := cond_lt_one (x := z) hr hcd h
    have := bell_pos z
    simp only [Function.mem_support, e1, one_mul]
    nlinarith

lemma below_limit {s t : Score} (hs : s.Legal) (ht : t.Legal) {L : ℝ} (h : Below s t L) {r : ℝ}
    (hr : r ∈ Ioo (-1 : ℝ) 1) : like r s t < L := by
  cases h with
  | first x a b h1 h2 h3 => exact cond_lt_one hr ht h3
  | second x a b h1 h2 h3 => exact cond_lt_one hr hs h3
  | low b d hb hd =>
    have w1 := ranges_lt hr hs ht (fun h => hd h.2)
    have w2 := ranges_lt hr ht hs (fun h => hb h.2)
    rw [ranges_symm hr ht hs] at w2
    simp only [areaE_bot, sub_zero] at w1 w2
    rcases min_choice b d with e | e <;> rw [e] <;> assumption
  | high a c ha hc =>
    have w1 := ranges_lt hr hs ht (fun h => hc h.1)
    have w2 := ranges_lt hr ht hs (fun h => ha h.1)
    rw [ranges_symm hr ht hs] at w2
    simp only [areaE_top] at w1 w2
    rcases max_choice a c with e | e <;> rw [e] <;> assumption

lemma below_tends {s t : Score} (hs : s.Legal) (ht : t.Legal) {L : ℝ} (h : Below s t L) :
    0 < L ∧ Tendsto (fun r => like r s t) (𝓝[<] 1) (𝓝 L) := by
  cases h with
  | first x a b h1 h2 h3 => exact ⟨one_pos, cond_inside h1 h2⟩
  | second x a b h1 h2 h3 => exact ⟨one_pos, cond_inside h1 h2⟩
  | low b d hb hd =>
    have m : ⊥ < min b d := lt_min hs ht
    have p : 0 < areaE (min b d) := by simpa using areaE_strictMono m
    refine ⟨div_pos p allArea_pos, ?_⟩
    have := (room_limit ⊥ b ⊥ d ht).div_const allArea
    have e : ∫ x, inside ⊥ b x * bell x * inside ⊥ d x = areaE (min b d) := by
      have := stretch_integral ⊥ (min b d) m.le
      rw [areaE_bot, sub_zero] at this
      rw [← this]
      congr 1; funext x
      simp only [inside, EReal.bot_lt_coe, true_and, lt_min_iff]
      by_cases h1 : (x : EReal) < b <;> by_cases h2 : (x : EReal) < d <;> simp [h1, h2]
    rwa [e] at this
  | high a c ha hc =>
    have m : max a c < ⊤ := max_lt hs ht
    have p : 0 < allArea - areaE (max a c) := by
      have := areaE_strictMono m; rw [areaE_top] at this; linarith
    refine ⟨div_pos p allArea_pos, ?_⟩
    have := (room_limit a ⊤ c ⊤ ht).div_const allArea
    have e : ∫ x, inside a ⊤ x * bell x * inside c ⊤ x = allArea - areaE (max a c) := by
      have := stretch_integral (max a c) ⊤ m.le
      rw [areaE_top] at this
      rw [← this]
      congr 1; funext x
      simp only [inside, EReal.coe_lt_top, and_true, max_lt_iff]
      by_cases h1 : a < (x : EReal) <;> by_cases h2 : c < (x : EReal) <;> simp [h1, h2]
    rwa [e] at this

/-- **Theorem 1 (c)** of copulas.rst for the Gaussian of two series, towards `u = v` or, with the
second series turned, towards `u + v = 1`. There is no best answer. -/
theorem gauss_none {rows : List CopulasGauss.Row} (h : ∀ q ∈ rows, q.Legal) (h0 : rows ≠ [])
    (hb : (∀ q ∈ rows, ∃ L, Below q.one q.two L) ∨ ∀ q ∈ rows, ∃ L, Below q.one q.two.turn L) :
    ¬HasBest rows := by
  have first : ∀ rows : List CopulasGauss.Row, (∀ q ∈ rows, q.Legal) → rows ≠ [] →
      (∀ q ∈ rows, ∃ L, Below q.one q.two L) → ¬HasBest rows := by
    intro rows h h0 hb
    have sum : ∃ L, Tendsto (CopulasGauss.logLik rows) (𝓝[<] 1) (𝓝 L) ∧
        ∀ r ∈ Ioo (-1 : ℝ) 1, CopulasGauss.logLik rows r ≤ L ∧
          (rows ≠ [] → CopulasGauss.logLik rows r < L) := by
      clear h0
      induction rows with
      | nil => exact ⟨0, by
          have : CopulasGauss.logLik [] = fun _ => 0 := by funext t; simp [CopulasGauss.logLik]
          rw [this]; exact tendsto_const_nhds, fun r _ => by simp [CopulasGauss.logLik]⟩
      | cons q rows ih =>
        obtain ⟨L, l1, l2⟩ := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
          fun x hx => hb x (List.mem_cons_of_mem _ hx)
        obtain ⟨g1, g2, g3⟩ := h q List.mem_cons_self
        obtain ⟨B, hB⟩ := hb q List.mem_cons_self
        obtain ⟨B0, lim⟩ := below_tends g1 g2 hB
        have lt : ∀ r ∈ Ioo (-1 : ℝ) 1,
            CopulasGauss.logLik (q :: rows) r < q.n * Real.log B + L := by
          intro r hr
          have a := Real.log_lt_log (like_pos hr g1 g2) (below_limit g1 g2 hB hr)
          have b := (l2 r hr).1
          simp only [CopulasGauss.logLik, List.map_cons, List.sum_cons] at b ⊢
          nlinarith
        refine ⟨q.n * Real.log B + L, ?_, fun r hr => ⟨(lt r hr).le, fun _ => lt r hr⟩⟩
        refine (((lim.log B0.ne').const_mul q.n).add l1).congr fun r => ?_
        simp [CopulasGauss.logLik]
    obtain ⟨L, l1, l2⟩ := sum
    rintro ⟨r, hr, hr'⟩
    exact absurd ((l2 r hr).2 h0) (not_lt.mpr (le_of_tendsto l1 (near_one'.mono hr')))
  rcases hb with hb | hb
  · exact first rows h h0 hb
  · have h' : ∀ q ∈ rows.map CopulasGauss.Row.turn, q.Legal := by
      intro x hx
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
      exact CopulasGauss.Row.turn_legal (h q hq)
    have := first _ h' (by simpa using h0) (by
      intro x hx
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
      exact hb q hq)
    rintro ⟨r, hr, hr'⟩
    have neg : ∀ s ∈ Ioo (-1 : ℝ) 1, -s ∈ Ioo (-1 : ℝ) 1 := fun s hs =>
      ⟨by linarith [hs.2], by linarith [hs.1]⟩
    refine this ⟨-r, neg r hr, fun s hs => ?_⟩
    rw [← logLik_turn h hs, ← logLik_turn h (neg r hr), neg_neg]
    exact hr' (-s) (neg s hs)

/-! ## The Gaussian with windows -/

/-- **Theorem 1, truncation**, of copulas.rst, for the Gaussian of two series: no row is ruled out
towards `u = v` and `S > 0`. With any windows `(l, r)`, `(l', r')` of the two series the
log-likelihood has no bound. -/
theorem gauss_windows_up {rows : List (CopulasGauss.Row × (EReal × EReal) × EReal × EReal)}
    (h : ∀ q ∈ rows, q.1.Legal ∧ q.2.1.1 < q.2.1.2 ∧ q.2.2.1 < q.2.2.2)
    (hc : ∀ q ∈ rows, ¬Out q.1.one q.1.two)
    (hS : 0 < CopulasGauss.powerSum (rows.map Prod.fst)) :
    Tendsto (fun r => (rows.map fun q => q.1.n * Real.log (like r q.1.one q.1.two
      / like r (.range q.2.1.1 q.2.1.2) (.range q.2.2.1 q.2.2.2))).sum) (𝓝[<] 1) atTop := by
  have legal : ∀ x ∈ rows.map Prod.fst, x.Legal := by
    intro x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    exact (h q hq).1
  obtain ⟨B, t, e⟩ := gauss_end legal
  have hB : B = ⊤ := (e.2 (by
    intro x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    exact hc q hq)).1 hS
  rw [hB, EReal.tendsto_coe_nhds_top_iff] at t
  refine tendsto_atTop_mono' _ ?_ t
  filter_upwards [near_one'] with r hr
  simp only [CopulasGauss.logLik, List.map_map]
  refine List.sum_le_sum fun q hq => ?_
  obtain ⟨⟨g1, g2, g3⟩, w1, w2⟩ := h q hq
  have p1 := like_pos hr g1 g2
  have p2 := like_pos (s := .range q.2.1.1 q.2.1.2) (t := .range q.2.2.1 q.2.2.2) hr w1 w2
  have le : like r (.range q.2.1.1 q.2.1.2) (.range q.2.2.1 q.2.2.2) ≤ 1 := by
    rw [like, div_le_one allArea_pos, allArea]
    exact integral_mono (under_integrable hr _ _ _ _ w2) integrable_bell fun x =>
      (le_abs_self _).trans (under_le hr _ _ _ _ w2 x)
  refine mul_le_mul_of_nonneg_left (Real.log_le_log p1 ?_) g3.le
  exact le_div_self p1.le p2 le

end Gaussian

end Surpyval.CopulasWindows

#print axioms Surpyval.CopulasWindows.windows_up
#print axioms Surpyval.CopulasWindows.windows_none
#print axioms Surpyval.CopulasWindows.windows_best
#print axioms Surpyval.CopulasWindows.gauss_none
#print axioms Surpyval.CopulasWindows.gauss_windows_up
