import SurpyvalProofs.CopulasGaussTouch
import SurpyvalProofs.CopulasTwoEnds

/-!
# When the Gaussian copula of two series has a best answer

`docs/proofs/copulas.rst`, Theorem 1 with its corollary for the Gaussian of two series, over
`-1 < r < 1`: the limits at both ends, and case (c).
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasGauss

open CopulasPeaks CopulasTwoEnds

/-- A row: what it says of each series, and its count or weight. -/
structure Row where
  one : Score
  two : Score
  n : ℝ

def Row.Legal (r : Row) : Prop := r.one.Legal ∧ r.two.Legal ∧ 0 < r.n

/-- The log-likelihood. -/
noncomputable def logLik (rows : List Row) (r : ℝ) : ℝ :=
  (rows.map fun q => q.n * Real.log (like r q.one q.two)).sum

/-- A score (minus and plus infinity among them) is in what is said of a series. -/
def Score.Holds (p : EReal) : Score → Prop
  | .at a => (a : EReal) = p
  | .range a b => a ≤ p ∧ p ≤ b

/-- Perfect dependence, `u = v`, rules the row out. -/
def Out (s t : Score) : Prop := ∀ p, ¬(s.Holds p ∧ t.Holds p)

/-- The ranges share a stretch. -/
def Shares (a b c d : EReal) : Prop := max a c < min b d

/-- The power of a row: of `1 / √(1 - r²)`. -/
noncomputable def power : Score → Score → ℝ
  | .at _, .at _ => 1
  | .at _, .range _ _ => 0
  | .range _ _, .at _ => 0
  | .range a b, .range c d => open Classical in if Shares a b c d then 0 else -1

/-! ## Every row's likelihood is above 0, and continuous -/

lemma like_pos {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {s t : Score} (hs : s.Legal) (ht : t.Legal) :
    0 < like r s t := by
  have p := one_sub_pos hr
  cases s with
  | «at» a => cases t with
    | «at» b => exact mul_pos (Real.rpow_pos_of_pos p _) (Real.exp_pos _)
    | range c d => exact cond_nonneg hr ht
  | range a b => cases t with
    | «at» c => exact cond_nonneg hr hs
    | range c d =>
      refine div_pos ?_ allArea_pos
      have nn : ∀ x, 0 ≤ inside a b x * bell x * cond r x c d := fun x =>
        mul_nonneg (mul_nonneg (inside_nonneg _ _ _) (bell_pos x).le) (cond_nonneg hr ht).le
      rw [integral_pos_iff_support_of_nonneg nn (under_integrable hr a b c d ht)]
      obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hs
      obtain ⟨y, h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h2
      have h3 : x < y := EReal.coe_lt_coe_iff.mp h3
      refine lt_of_lt_of_le ?_ (measure_mono (s := Ioo x y) fun z hz => ?_)
      · rw [Real.volume_Ioo]; exact ENNReal.ofReal_pos.mpr (by linarith)
      · have e1 : inside a b z = 1 := by
          unfold inside
          exact ite_eq_left ⟨h1.trans (EReal.coe_lt_coe_iff.mpr hz.1),
            (EReal.coe_lt_coe_iff.mpr hz.2).trans h4⟩
        simp only [Function.mem_support, e1, one_mul]
        exact (mul_pos (bell_pos z) (cond_nonneg hr ht)).ne'

lemma spread_cont {r : ℝ} : ContinuousAt spread r := by
  have : Continuous spread := by unfold spread; fun_prop
  exact this.continuousAt

lemma cond_cont {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) (a b : EReal) :
    ContinuousAt (fun r => cond r x a b) r := by
  have one : ∀ e : EReal, ContinuousAt (fun r : ℝ => areaE (std (r * x) (spread r) e)) r :=
    fun e => ContinuousAt.comp (g := fun q : ℝ × ℝ => areaE (std q.2 q.1 e))
      (f := fun r : ℝ => (spread r, r * x)) (continuousAt_areaE (spread_pos hr) e)
      (spread_cont.prodMk (by fun_prop))
  exact ((one b).sub (one a)).div_const _

lemma like_cont {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {s t : Score} (ht : t.Legal) :
    ContinuousAt (fun r => like r s t) r := by
  have p := (one_sub_pos hr).ne'
  cases s with
  | «at» a => cases t with
    | «at» b =>
      have c1 : ContinuousAt (fun r : ℝ => 1 - r ^ 2) r := by fun_prop
      have c2 : ContinuousAt (fun r : ℝ => -(r ^ 2 * (a ^ 2 + b ^ 2) - 2 * r * a * b)) r := by
        fun_prop
      exact (c1.rpow_const (Or.inl p)).mul
        ((c2.div (continuousAt_const.mul c1) (mul_ne_zero two_ne_zero p)).rexp)
    | range c d => exact cond_cont hr a c d
  | range a b => cases t with
    | «at» c => exact cond_cont hr c a b
    | range c d =>
      refine ContinuousAt.div_const ?_ _
      have near : ∀ᶠ s in 𝓝 r, s ∈ Ioo (-1 : ℝ) 1 := isOpen_Ioo.mem_nhds hr
      exact continuousAt_of_dominated (bound := bell)
        (near.mono fun s hs => under_measurable hs a b c d)
        (near.mono fun s hs => Eventually.of_forall (under_le hs a b c d ht)) integrable_bell
        (Eventually.of_forall fun x => (cond_cont hr x c d).const_mul _)

lemma logLik_cont {rows : List Row} (h : ∀ q ∈ rows, q.Legal) :
    ContinuousOn (logLik rows) (Ioo (-1) 1) := by
  intro r hr
  refine ContinuousAt.continuousWithinAt ?_
  exact tendsto_list_sum rows fun q hq => ((like_cont hr (h q hq).2.1).log
    (like_pos hr (h q hq).1 (h q hq).2.1).ne').const_mul q.n

/-! ## Each row near `r = 1` -/

/-- `1 / √(1 - r²)`, in the place of `θ`. -/
noncomputable def far (r : ℝ) : ℝ := (spread r)⁻¹

lemma far_top : Tendsto far (𝓝[<] 1) atTop := tendsto_inv_nhdsGT_zero.comp spread_to_zero

/-- A likelihood that is at most `C e^(-d / s²)` over `s^m`, `m` 0 or 1, dies. -/
lemma dies_of {f : ℝ → ℝ} (pos : ∀ᶠ r in 𝓝[<] (1 : ℝ), 0 < f r) {d C : ℝ} (hd : 0 < d)
    (hC : 0 < C) (N : ℕ) (h : ∀ᶠ r in 𝓝[<] (1 : ℝ),
      f r * spread r ^ N ≤ C * Real.exp (-d / spread r ^ 2)) : Dies (𝓝[<] 1) far f := by
  refine ⟨Real.log C, N, d, hd, ?_⟩
  filter_upwards [pos, h, near_one', far_top.eventually_ge_atTop 1] with r h1 h2 hr h3
  have s := spread_pos hr
  have L := Real.log_le_log (mul_pos h1 (pow_pos s N)) h2
  rw [Real.log_mul h1.ne' (pow_pos s N).ne', Real.log_mul hC.ne' (Real.exp_ne_zero _),
    Real.log_exp, Real.log_pow] at L
  have e : Real.log (far r) = -Real.log (spread r) := Real.log_inv _
  have k : d * far r ≤ d / spread r ^ 2 := by
    have : far r ≤ far r * far r := le_mul_of_one_le_right (by linarith) h3
    have q : d / spread r ^ 2 = d * (far r * far r) := by
      rw [far, div_eq_mul_inv, ← mul_inv, sq]
    rw [q]; exact mul_le_mul_of_nonneg_left this hd.le
  have q : -d / spread r ^ 2 = -(d / spread r ^ 2) := neg_div _ _
  rw [e]; rw [q] at L; linarith

/-- A likelihood that has a limit above 0 goes with the power 0. -/
lemma goes_zero {f : ℝ → ℝ} {L : ℝ} (hL : 0 < L) (h : Tendsto f (𝓝[<] 1) (𝓝 L)) :
    Goes (𝓝[<] 1) far f 0 := ⟨Real.log L, by simpa using h.log hL.ne'⟩

/-- A row that is ruled out dies. -/
lemma out_dies {s t : Score} (hs : s.Legal) (ht : t.Legal) (h : Out s t) :
    Dies (𝓝[<] 1) far (fun r => like r s t) := by
  have pos : ∀ᶠ r in 𝓝[<] (1 : ℝ), 0 < like r s t := near_one'.mono fun r hr => like_pos hr hs ht
  -- a score outside a range, evenly near `r = 1`
  have single : ∀ (x : ℝ) (a b : EReal), ¬(a ≤ x ∧ (x : EReal) ≤ b) → ∃ d > 0, ∃ C > 0,
      ∀ᶠ r in 𝓝[<] (1 : ℝ), cond r x a b ≤ C * Real.exp (-d / spread r ^ 2) := by
    intro x a b hx
    rcases lt_or_ge (x : EReal) a with h1 | h1
    · obtain ⟨d, hd, C, hC, e⟩ := cond_far_above h1 b
      exact ⟨d, hd, C, hC, e.mono fun r hr => hr x le_rfl⟩
    · have h2 : b < x := not_le.mp fun h2 => hx ⟨h1, h2⟩
      obtain ⟨d, hd, C, hC, e⟩ := cond_far_below h2 a
      exact ⟨d, hd, C, hC, e.mono fun r hr => hr x le_rfl⟩
  cases s with
  | «at» a => cases t with
    | «at» b =>
      have hab : a ≠ b := fun e => h a ⟨rfl, by rw [e]; rfl⟩
      obtain ⟨d, hd, C, hC, e⟩ := apart_small hab
      exact dies_of pos hd hC 1 (by simpa [like] using e)
    | range c d =>
      obtain ⟨d', hd, C, hC, e⟩ := single a c d fun hx => h a ⟨rfl, hx⟩
      exact dies_of pos hd hC 0 (by simpa [like] using e)
  | range a b => cases t with
    | «at» c =>
      obtain ⟨d', hd, C, hC, e⟩ := single c a b fun hx => h c ⟨hx, rfl⟩
      exact dies_of pos hd hC 0 (by simpa [like] using e)
    | range c d =>
      have ap : b < c ∨ d < a := by
        by_contra hn
        push Not at hn
        exact h (max a c) ⟨⟨le_max_left _ _, max_le (le_of_lt hs) hn.1⟩,
          ⟨le_max_right _ _, max_le hn.2 (le_of_lt ht)⟩⟩
      obtain ⟨e, he, C, hC, e'⟩ := ranges_apart hs ht ap
      refine dies_of pos he (div_pos hC allArea_pos) 0 ?_
      filter_upwards [e'] with r hr
      simp only [pow_zero, mul_one, like]
      rw [div_mul_eq_mul_div]
      exact div_le_div_of_nonneg_right hr allArea_pos.le

/-- **Theorem 1 (b)** of copulas.rst for one row of the Gaussian: a row that is not ruled out goes
with its power. -/
lemma not_out_goes {s t : Score} (hs : s.Legal) (ht : t.Legal) (h : ¬Out s t) :
    Goes (𝓝[<] 1) far (fun r => like r s t) (power s t) := by
  simp only [Out, not_forall, not_not] at h
  obtain ⟨p, h1, h2⟩ := h
  have single : ∀ (x : ℝ) (a b : EReal), a < b → a ≤ x → (x : EReal) ≤ b →
      Goes (𝓝[<] 1) far (fun r => cond r x a b) 0 := by
    intro x a b hab h1 h2
    rcases h1.eq_or_lt with h1 | h1
    · exact goes_zero (by norm_num) (cond_end (Or.inl ⟨h1, h1 ▸ hab⟩))
    · rcases h2.eq_or_lt with h2 | h2
      · exact goes_zero (by norm_num) (cond_end (Or.inr ⟨h1, h2.symm⟩))
      · exact goes_zero one_pos (cond_inside h1 h2)
  cases s with
  | «at» a => cases t with
    | «at» b =>
      have e : b = a := EReal.coe_eq_coe_iff.mp (h2.trans h1.symm)
      subst e
      refine ⟨Real.log (Real.exp (b ^ 2 / 2)), ((tied_limit b).log (Real.exp_ne_zero _)).congr' ?_⟩
      filter_upwards [near_one'] with r hr
      have s := spread_pos hr
      have g : 0 < gauss r b b := like_pos (s := .at b) (t := .at b) hr trivial trivial
      rw [Real.log_mul g.ne' s.ne', far, Real.log_inv]
      simp [like, power]
    | range c d => rw [← h1] at h2; exact single a c d ht h2.1 h2.2
  | range a b => cases t with
    | «at» c => rw [← h2] at h1; exact single c a b hs h1.1 h1.2
    | range c d =>
      by_cases hsh : Shares a b c d
      · obtain ⟨x, x1, x2⟩ := EReal.lt_iff_exists_real_btwn.mp hsh
        obtain ⟨y, y1, y2⟩ := EReal.lt_iff_exists_real_btwn.mp x2
        have pos := room_pos (EReal.coe_lt_coe_iff.mp y1) (((le_max_left a c).trans_lt x1).le)
          ((y2.trans_le (min_le_left b d)).le) (((le_max_right a c).trans_lt x1).le)
          ((y2.trans_le (min_le_right b d)).le)
        have := goes_zero (div_pos pos allArea_pos) ((room_limit a b c d ht).div_const allArea)
        simpa [power, hsh, like] using this
      · -- the ranges share one score, an end of both
        have hle : min b d ≤ max a c := not_lt.mp hsh
        have p1 : max a c ≤ p := max_le h1.1 h2.1
        have p2 : p ≤ min b d := le_min h1.2 h2.2
        have e1 : max a c = p := le_antisymm p1 (p2.trans hle)
        have e2 : min b d = p := le_antisymm (hle.trans p1) p2
        have hs : a < b := hs
        have ht : c < d := ht
        have value : ∀ w : ℝ, 0 < Real.exp (-w ^ 2 / 2) / (2 * Real.pi) := fun w => by positivity
        have done : ∀ {a d : EReal} {w : ℝ}, a < w → (w : EReal) < d →
            Goes (𝓝[<] 1) far (fun r => like r (.range a w) (.range w d)) (-1) := by
          intro a d w ha hd
          refine ⟨_, ((gauss_touch ha hd).log (value w).ne').congr' ?_⟩
          filter_upwards [near_one'] with r hr
          have s := spread_pos hr
          rw [Real.log_div (like_pos (s := .range a w) (t := .range w d) hr ha hd).ne' s.ne', far,
            Real.log_inv]
          ring
        have pw : power (.range a b) (.range c d) = -1 := by simp [power, hsh]
        rw [pw]
        rcases le_total a c with hac | hac
        · -- `c = p = b`
          rw [max_eq_right hac] at e1
          have hb : b = p := by
            rcases min_choice b d with h | h
            · rw [← h, e2]
            · rw [h] at e2; exact absurd (e1.trans e2.symm) ht.ne
          have n1 : p ≠ ⊥ := by rw [← hb]; exact (bot_le.trans_lt hs).ne'
          have n2 : p ≠ ⊤ := by rw [← e1]; exact (ht.trans_le le_top).ne
          lift p to ℝ using ⟨n2, n1⟩
          subst e1; subst hb
          exact done hs ht
        · -- `a = p = d`, the other way round
          rw [max_eq_left hac] at e1
          have hd : d = p := by
            rcases min_choice b d with h | h
            · rw [h] at e2; exact absurd (e1.trans e2.symm) hs.ne
            · rw [← h, e2]
          have n1 : p ≠ ⊥ := by rw [← hd]; exact (bot_le.trans_lt ht).ne'
          have n2 : p ≠ ⊤ := by rw [← e1]; exact (hs.trans_le le_top).ne
          lift p to ℝ using ⟨n2, n1⟩
          subst e1; subst hd
          obtain ⟨k, hk⟩ := done ht hs
          refine ⟨k, hk.congr' ?_⟩
          filter_upwards [near_one'] with r hr
          rw [ranges_symm hr ht hs]

/-! ## Theorem 1 -/

/-- The second series of a row turned. -/
noncomputable def Row.turn (q : Row) : Row := ⟨q.one, q.two.turn, q.n⟩

lemma Score.turn_legal {s : Score} (h : s.Legal) : s.turn.Legal := by
  cases s with
  | «at» a => trivial
  | range a b => exact EReal.neg_lt_neg_iff.mpr h

lemma Row.turn_legal {q : Row} (h : q.Legal) : q.turn.Legal := ⟨h.1, Score.turn_legal h.2.1, h.2.2⟩

/-- The log-likelihood at `-r` is that at `r` of the rows turned. -/
lemma logLik_turn {rows : List Row} (h : ∀ q ∈ rows, q.Legal) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) :
    logLik rows (-r) = logLik (rows.map Row.turn) r := by
  simp only [logLik, List.map_map]
  congr 1
  refine List.map_congr_left fun q hq => ?_
  simp only [Function.comp, Row.turn]
  rw [like_turn hr (h q hq).1 (h q hq).2.1]

/-- `S` of the page towards `u = v`. -/
noncomputable def powerSum (rows : List Row) : ℝ := (rows.map fun q => q.n * power q.one q.two).sum

/-- The limit at an end, for the rows seen towards `u = v`: minus infinity if one is ruled out or if
the powers sum to less than 0, infinity if none is and they sum to more, and finite for 0. -/
def IsEnd (rows : List Row) (B : EReal) : Prop :=
  ((∃ q ∈ rows, Out q.one q.two) → B = ⊥) ∧ ((∀ q ∈ rows, ¬Out q.one q.two) →
    (0 < powerSum rows → B = ⊤) ∧ (powerSum rows < 0 → B = ⊥) ∧
      (powerSum rows = 0 → B ≠ ⊥ ∧ B ≠ ⊤))

/-- **Theorem 1 (a), (b)** of copulas.rst for the Gaussian, `r → 1`. -/
theorem gauss_end {rows : List Row} (h : ∀ q ∈ rows, q.Legal) :
    ∃ B : EReal, Tendsto (fun r => (logLik rows r : EReal)) (𝓝[<] 1) (𝓝 B) ∧ IsEnd rows B := by
  -- one row at a time, with its power beside it
  have key : ∀ rows : List Row, (∀ q ∈ rows, q.Legal) →
      (∀ q ∈ rows, ¬Out q.one q.two) → ∃ c, Tendsto (fun r => logLik rows r
        - powerSum rows * Real.log (far r)) (𝓝[<] 1) (𝓝 c) := by
    intro rows h hn
    induction rows with
    | nil => exact ⟨0, by simp [logLik, powerSum]⟩
    | cons q rows ih =>
      obtain ⟨c, hc⟩ := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
        fun x hx => hn x (List.mem_cons_of_mem _ hx)
      have hq := h q List.mem_cons_self
      obtain ⟨c', hc'⟩ := not_out_goes hq.1 hq.2.1 (hn q List.mem_cons_self)
      refine ⟨q.n * c' + c, ((hc'.const_mul q.n).add hc).congr fun r => ?_⟩
      simp only [logLik, powerSum, List.map_cons, List.sum_cons]; ring
  have lg := Real.tendsto_log_atTop.comp far_top
  by_cases ho : ∃ q ∈ rows, Out q.one q.two
  · refine ⟨⊥, EReal.tendsto_coe_nhds_bot_iff.mpr ?_, fun _ => rfl, fun h' =>
      absurd ho (by push Not; exact h')⟩
    have := total_dies far_top (rows := rows.map fun q => (q.n, fun r => like r q.one q.two))
      (by
        intro x hx
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
        exact (h q hq).2.2)
      (by
        intro x hx
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
        by_cases o : Out q.one q.two
        · exact Or.inr (out_dies (h q hq).1 (h q hq).2.1 o)
        · exact Or.inl ⟨_, not_out_goes (h q hq).1 (h q hq).2.1 o⟩)
      (by
        obtain ⟨q, hq, o⟩ := ho
        exact ⟨_, List.mem_map.mpr ⟨q, hq, rfl⟩, out_dies (h q hq).1 (h q hq).2.1 o⟩)
    refine this.congr fun r => ?_
    simp only [total, logLik, List.map_map]; rfl
  · push Not at ho
    obtain ⟨c, hc⟩ := key rows h ho
    have back : ∀ r, logLik rows r - powerSum rows * Real.log (far r)
        + powerSum rows * Real.log (far r) = logLik rows r := fun r => by ring
    have no : (∃ q ∈ rows, Out q.one q.two) → False := fun ⟨q, hq, o⟩ => ho q hq o
    rcases lt_trichotomy (powerSum rows) 0 with s | s | s
    · exact ⟨⊥, EReal.tendsto_coe_nhds_bot_iff.mpr
        ((hc.add_atBot (lg.const_mul_atTop_of_neg s)).congr back), fun _ => rfl, fun _ =>
        ⟨fun h => absurd h (not_lt.mpr s.le), fun _ => rfl, fun h => absurd h s.ne⟩⟩
    · exact ⟨(c : EReal), (continuous_coe_real_ereal.tendsto c).comp (by simpa [s] using hc),
        fun o => (no o).elim, fun _ => ⟨fun h => absurd h (by simp [s]),
        fun h => absurd h (by simp [s]), fun _ => ⟨EReal.coe_ne_bot c, EReal.coe_ne_top c⟩⟩⟩
    · exact ⟨⊤, EReal.tendsto_coe_nhds_top_iff.mpr
        ((hc.add_atTop (lg.const_mul_atTop s)).congr back), fun o => (no o).elim,
        fun _ => ⟨fun _ => rfl, fun h => absurd h (not_lt.mpr s.le), fun h => absurd h s.ne'⟩⟩

/-- The log-likelihood has a highest value over `-1 < r < 1`. -/
def HasBest (rows : List Row) : Prop :=
  ∃ r ∈ Ioo (-1 : ℝ) 1, ∀ s ∈ Ioo (-1 : ℝ) 1, logLik rows s ≤ logLik rows r

/-- **Theorem 1** of copulas.rst, whole, for the Gaussian of two series. The log-likelihood has a
limit at each end, minus or plus infinity or a number as the rows say, those of the end `r → -1`
with the second series turned. There is a best answer exactly if some parameter is at least as good
as both limits. -/
theorem gauss_best_iff {rows : List Row} (h : ∀ q ∈ rows, q.Legal) :
    ∃ B B' : EReal, IsEnd rows B ∧ IsEnd (rows.map Row.turn) B' ∧
      Tendsto (fun r => (logLik rows r : EReal)) (𝓝[<] 1) (𝓝 B) ∧
      Tendsto (fun r => (logLik rows r : EReal)) (𝓝[>] (-1)) (𝓝 B') ∧
      (HasBest rows ↔ ∃ r ∈ Ioo (-1 : ℝ) 1, max B' B ≤ logLik rows r) := by
  obtain ⟨B, t, e⟩ := gauss_end h
  have h' : ∀ q ∈ rows.map Row.turn, q.Legal := by
    intro x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    exact Row.turn_legal (h q hq)
  obtain ⟨B', t', e'⟩ := gauss_end h'
  have neg : Tendsto (fun r : ℝ => -r) (𝓝[>] (-1)) (𝓝[<] 1) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have : Tendsto (fun r : ℝ => -r) (𝓝 (-1)) (𝓝 1) := by
        simpa using (continuous_neg (G := ℝ)).tendsto (-1)
      exact this.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with r hr
      have : -1 < r := hr
      simp only [mem_Iio]; linarith
  have t2 : Tendsto (fun r => (logLik rows r : EReal)) (𝓝[>] (-1)) (𝓝 B') := by
    refine (t'.comp neg).congr' ?_
    filter_upwards [Ioo_mem_nhdsGT (show (-1 : ℝ) < 1 by norm_num)] with r hr
    have hr' : -r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.2], by linarith [hr.1]⟩
    simp only [Function.comp]
    rw [← logLik_turn h hr', neg_neg]
  refine ⟨B, B', e, e', t, t2, ?_⟩
  exact two_ends (logLik_cont h)
    (le_principal_iff.mpr (Ioo_mem_nhdsGT (by norm_num)))
    (le_principal_iff.mpr (Ioo_mem_nhdsLT (by norm_num))) cover_stretch t2 t

/-- **Corollary** of Theorem 1 of copulas.rst for the Gaussian of two series: every row is seen in
both. There is a best answer exactly if some row has `u ≠ v` and some row, the same or another, has
`u + v ≠ 1`: two scores that are not the same, and not opposite. -/
theorem gauss_best_iff_seen {I : List (ℝ × ℝ × ℝ)} (hn : ∀ q ∈ I, 0 < q.2.2) (h0 : I ≠ []) :
    HasBest (I.map fun q => ⟨.at q.1, .at q.2.1, q.2.2⟩) ↔
      (∃ q ∈ I, q.1 ≠ q.2.1) ∧ ∃ q ∈ I, q.1 ≠ -q.2.1 := by
  set rows : List Row := I.map fun q => ⟨.at q.1, .at q.2.1, q.2.2⟩ with hrows
  have legal : ∀ q ∈ rows, q.Legal := by
    intro x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    exact ⟨trivial, trivial, hn q hq⟩
  -- the sum of the powers is the sum of the weights
  have S1 : 0 < powerSum rows := by
    refine List.sum_pos _ (fun x hx => ?_) (by simpa [hrows] using h0)
    simp only [hrows, List.map_map, List.mem_map] at hx
    obtain ⟨q, hq, rfl⟩ := hx
    simpa [power] using hn q hq
  have S2 : 0 < powerSum (rows.map Row.turn) := by
    refine List.sum_pos _ (fun x hx => ?_) (by simpa [hrows] using h0)
    simp only [hrows, List.map_map, List.mem_map] at hx
    obtain ⟨q, hq, rfl⟩ := hx
    simpa [power, Row.turn, Score.turn] using hn q hq
  have o : ∀ a b : ℝ, Out (.at a) (.at b) ↔ a ≠ b := by
    intro a b
    constructor
    · intro h e; exact h a ⟨rfl, by rw [e]; rfl⟩
    · rintro h p ⟨h1, h2⟩; exact h (EReal.coe_eq_coe_iff.mp (h1.trans h2.symm))
  obtain ⟨B, B', e, e', -, -, iff⟩ := gauss_best_iff legal
  rw [iff]
  have k1 : B = ⊥ ↔ ∃ q ∈ I, q.1 ≠ q.2.1 := by
    constructor
    · intro hB
      by_contra hc
      push Not at hc
      have := (e.2 (by
        intro x hx
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
        simp only [o, not_not]; exact hc q hq)).1 S1
      rw [hB] at this; exact absurd this bot_ne_top
    · rintro ⟨q, hq, h⟩
      exact e.1 ⟨_, List.mem_map.mpr ⟨q, hq, rfl⟩, (o _ _).mpr h⟩
  have k1' : B = ⊥ ∨ B = ⊤ := by
    by_cases hc : ∃ q ∈ I, q.1 ≠ q.2.1
    · exact Or.inl (k1.mpr hc)
    · push Not at hc
      exact Or.inr ((e.2 (by
        intro x hx
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
        simp only [o, not_not]; exact hc q hq)).1 S1)
  have k2 : (B' = ⊥ ↔ ∃ q ∈ I, q.1 ≠ -q.2.1) ∧ (B' = ⊥ ∨ B' = ⊤) := by
    have yes : (∃ q ∈ I, q.1 ≠ -q.2.1) → B' = ⊥ := by
      rintro ⟨q, hq, h⟩
      refine e'.1 ⟨_, List.mem_map.mpr ⟨_, List.mem_map.mpr ⟨q, hq, rfl⟩, rfl⟩, ?_⟩
      exact (o _ _).mpr h
    have no : (¬∃ q ∈ I, q.1 ≠ -q.2.1) → B' = ⊤ := by
      intro hc
      push Not at hc
      refine (e'.2 ?_).1 S2
      intro x hx
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hy
      exact fun ho => (o _ _).mp ho (hc q hq)
    by_cases hc : ∃ q ∈ I, q.1 ≠ -q.2.1
    · exact ⟨⟨fun _ => hc, yes⟩, Or.inl (yes hc)⟩
    · exact ⟨⟨fun h => absurd (h.symm.trans (no hc)) bot_ne_top, yes⟩, Or.inr (no hc)⟩
  constructor
  · rintro ⟨r, -, h⟩
    have fin : (logLik rows r : EReal) < ⊤ := EReal.coe_lt_top _
    refine ⟨k1.mp (k1'.resolve_right fun hB => ?_), k2.1.mp (k2.2.resolve_right fun hB => ?_)⟩
    · rw [hB] at h; exact absurd ((le_max_right _ _).trans h) (not_le.mpr fin)
    · rw [hB] at h; exact absurd ((le_max_left _ _).trans h) (not_le.mpr fin)
  · rintro ⟨h1, h2⟩
    refine ⟨0, by norm_num, ?_⟩
    rw [k1.mpr h1, k2.1.mpr h2, max_self]; exact bot_le

end Surpyval.CopulasGauss

#print axioms Surpyval.CopulasGauss.gauss_best_iff
#print axioms Surpyval.CopulasGauss.gauss_best_iff_seen
