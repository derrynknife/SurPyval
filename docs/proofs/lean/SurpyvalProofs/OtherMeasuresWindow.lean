import SurpyvalProofs.OtherMeasuresRate
import SurpyvalProofs.DirectSpacingsWindow

/-!
# The Exponential and the Rayleigh by spacings, in a window

**Theorem 25** of `docs/proofs/other_measures.rst`. All ages are seen only in one window. `y` is the age, or half its square, from `y₀` to `y₁` over the window, or without an end.

* `WRow`: a failure at a `y`, or in a range of `y`, all in the window; `rowValue`: the log of its density or chance given the window.
* `window_one_best`: with no end of the window there is exactly one best rate; `window_best_iff`: with an end, exactly if the mean, by weight, of the middles of the rows is below the middle of the window; `window_only_top`: one top at most.
* `spacings_window_rate`: the product of spacings in the window (`product` of `DirectSpacingsWindow.lean`) is the likelihood of such rows.
-/

open Real Set Filter Topology

namespace Surpyval.OtherMeasuresWindow

open OtherMeasuresRate

/-! ## A slope that falls -/

/-- `S` is the slope of `v` on `l > 0`, and falls strictly to a number below 0. -/
structure Falls (v S : ℝ → ℝ) : Prop where
  slope : ∀ l, 0 < l → HasDerivAt v (S l) l
  falls : StrictAntiOn S (Ioi 0)
  far : ∃ l, 0 < l ∧ S l < 0

variable {v S : ℝ → ℝ}

lemma Falls.concave (h : Falls v S) : StrictConcaveOn ℝ (Ioi 0) v := by
  refine StrictAntiOn.strictConcaveOn_of_deriv (convex_Ioi 0) (fun l hl => (h.slope l hl).continuousAt.continuousWithinAt) ?_
  rw [interior_Ioi]
  intro l hl l' hl' hlt
  rw [(h.slope l hl).deriv, (h.slope l' hl').deriv]; exact h.falls hl hl' hlt

/-- If the slope is above 0 somewhere there is a highest point. -/
lemma Falls.best (h : Falls v S) (hc : ContinuousOn S (Ioi 0)) (hp : ∃ l, 0 < l ∧ 0 < S l) : ∃ l, Highest v (Ioi 0) l := by
  obtain ⟨a, ha, ha'⟩ := hp
  obtain ⟨b, hb, hb'⟩ := h.far
  have hab : a < b := by
    by_contra hn
    rcases (not_lt.1 hn).eq_or_lt with e | e
    · rw [e] at hb'; linarith
    · linarith [h.falls hb ha e]
  obtain ⟨c, hc1, hc2⟩ := intermediate_value_Icc' hab.le (hc.mono fun x hx => ha.trans_le hx.1) (show (0:ℝ) ∈ Icc (S b) (S a) from ⟨hb'.le, ha'.le⟩)
  have c0 : 0 < c := ha.trans_le hc1.1
  exact ⟨c, (GeneralBest.highest_iff_slope isOpen_Ioi h.concave h.slope c0).2 hc2⟩

/-- If it is nowhere above 0 there is none. -/
lemma Falls.none (h : Falls v S) (hp : ∀ l, 0 < l → S l ≤ 0) : ¬∃ l, Highest v (Ioi 0) l := by
  rintro ⟨l, hl⟩
  have l0 : 0 < l := hl.1
  have z := (GeneralBest.highest_iff_slope isOpen_Ioi h.concave h.slope l0).1 hl
  have := h.falls (show l / 2 ∈ Ioi 0 from half_pos l0) l0 (by linarith)
  linarith [hp (l / 2) (half_pos l0)]

lemma Falls.unique (h : Falls v S) : (∃ l, Highest v (Ioi 0) l) → ∃! l, Highest v (Ioi 0) l := fun ⟨l, hl⟩ => ⟨l, hl, fun _ hl' => GeneralBest.highest_unique h.concave hl' hl⟩

/-! ## The rate and a width -/

/-- `x ^ 2 exp x / (exp x - 1) ^ 2`, the page's `m`. -/
noncomputable def page (x : ℝ) : ℝ := x ^ 2 * exp x / (exp x - 1) ^ 2

/-- It is `((x / 2) / sinh (x / 2)) ^ 2`. -/
lemma page_sinh {x : ℝ} (hx : 0 < x) : page x = ((x / 2) / sinh (x / 2)) ^ 2 := by
  have q : 0 < exp x - 1 := sub_pos.2 (one_lt_exp_iff.2 hx)
  have s : 0 < sinh (x / 2) := sinh_pos_iff.2 (by linarith)
  have e : (2 * sinh (x / 2)) ^ 2 * exp x = (exp x - 1) ^ 2 := by
    have a : exp x = exp (x / 2) * exp (x / 2) := by rw [← exp_add]; congr 1; ring
    have b : exp (x / 2) * exp (-(x / 2)) = 1 := by rw [← exp_add]; simp
    rw [sinh_eq, a]
    linear_combination (-(2 * exp (x / 2) ^ 2 - exp (x / 2) * exp (-(x / 2)) - 1)) * b
  unfold page
  rw [div_pow, div_eq_div_iff (by positivity) (by positivity), ← e]; ring

lemma sinh_over {x y : ℝ} (hx : 0 < x) (h : x < y) : x / sinh x > y / sinh y := by
  have d : ∀ t, HasDerivAt (fun t => t * cosh t - sinh t) (t * sinh t) t := fun t => (((hasDerivAt_id t).mul (hasDerivAt_cosh t)).sub (hasDerivAt_sinh t)).congr_deriv (by simp only [id]; ring)
  have up : StrictMonoOn (fun t => t * cosh t - sinh t) (Ici 0) := strictMonoOn_of_deriv_pos (convex_Ici 0) (fun t _ => (d t).continuousAt.continuousWithinAt) fun t ht => by
    rw [interior_Ici] at ht; rw [(d t).deriv]; exact mul_pos ht (sinh_pos_iff.2 ht)
  have pos : ∀ t, 0 < t → 0 < t * cosh t - sinh t := fun t ht => by have := up (mem_Ici.2 le_rfl) (mem_Ici.2 ht.le) ht; simpa using this
  have an : StrictAntiOn (fun t => t / sinh t) (Ioi 0) := by
    have d2 : ∀ t, 0 < t → HasDerivAt (fun t => t / sinh t) ((1 * sinh t - t * cosh t) / sinh t ^ 2) t := fun t ht => (hasDerivAt_id t).div (hasDerivAt_sinh t) (sinh_pos_iff.2 ht).ne'
    refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun t ht => (d2 t ht).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Ioi] at ht
    rw [(d2 t ht).deriv]
    exact div_neg_of_neg_of_pos (by linarith [pos t ht]) (pow_pos (sinh_pos_iff.2 ht) 2)
  exact an hx (hx.trans h) h

lemma sinh_over_one {x : ℝ} (hx : 0 < x) : x / sinh x < 1 := (div_lt_one (sinh_pos_iff.2 hx)).2 (self_lt_sinh_iff.2 hx)

lemma page_falls {x y : ℝ} (hx : 0 < x) (h : x < y) : page y < page x := by
  rw [page_sinh hx, page_sinh (hx.trans h)]
  exact pow_lt_pow_left₀ (sinh_over (by linarith) (by linarith)) (div_nonneg (by linarith) (sinh_pos_iff.2 (by linarith)).le) two_ne_zero

lemma page_lt_one {x : ℝ} (hx : 0 < x) : page x < 1 := by
  rw [page_sinh hx]
  exact pow_lt_one₀ (div_nonneg (by linarith) (sinh_pos_iff.2 (by linarith)).le) (sinh_over_one (by linarith)) two_ne_zero

lemma pull_slope {w l : ℝ} (hw : 0 < w) (hl : 0 < l) : HasDerivAt (pull w) (-(page (l * w) / l ^ 2)) l := by
  have q : 0 < exp (l * w) - 1 := sub_pos.2 (one_lt_exp_iff.2 (mul_pos hl hw))
  have d := ((hasDerivAt_const l w).div ((((hasDerivAt_id l).mul_const w).exp).sub_const 1) q.ne')
  refine d.congr_deriv ?_
  simp only [id, page]; field_simp; ring

/-- Two widths: the narrower one bends more. -/
lemma pull_gap_falls {w W : ℝ} (hw : 0 < w) (h : w < W) : StrictAntiOn (fun l => pull w l - pull W l) (Ioi 0) := by
  have d : ∀ l, 0 < l → HasDerivAt (fun l => pull w l - pull W l) (-(page (l * w) / l ^ 2) - -(page (l * W) / l ^ 2)) l := fun l hl => (pull_slope hw hl).sub (pull_slope (hw.trans h) hl)
  refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun l hl => (d l hl).continuousAt.continuousWithinAt) fun l hl => ?_
  rw [interior_Ioi] at hl
  have l0 : 0 < l := hl
  rw [(d l hl).deriv]
  have := page_falls (mul_pos l0 hw) (mul_lt_mul_of_pos_left h l0)
  have := div_lt_div_of_pos_right this (pow_pos l0 2)
  linarith

lemma one_over_gap_falls {W : ℝ} (hW : 0 < W) : StrictAntiOn (fun l => 1 / l - pull W l) (Ioi 0) := by
  have d : ∀ l, 0 < l → HasDerivAt (fun l => 1 / l - pull W l) (-(1 / l ^ 2) - -(page (l * W) / l ^ 2)) l := fun l hl => ((((hasDerivAt_const l (1:ℝ)).div (hasDerivAt_id l) (ne_of_gt hl))).congr_deriv (by simp only [id]; ring)).sub (pull_slope hW hl)
  refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun l hl => (d l hl).continuousAt.continuousWithinAt) fun l hl => ?_
  rw [interior_Ioi] at hl
  have l0 : 0 < l := hl
  rw [(d l hl).deriv]
  have := page_lt_one (mul_pos l0 hW)
  have := div_lt_div_of_pos_right this (pow_pos l0 2)
  linarith

/-- `pull w l - 1 / l → - w / 2` as `l → 0`. -/
lemma pull_zero {w : ℝ} (hw : 0 < w) : Tendsto (fun l => pull w l - 1 / l) (𝓝[>] 0) (𝓝 (-(w / 2))) := by
  -- with `x = l w`: `w (x - (exp x - 1)) / (x (exp x - 1))`
  have e1 : Tendsto (fun x : ℝ => (exp x - 1) / x) (𝓝[>] 0) (𝓝 1) := by
    have := (hasDerivAt_iff_tendsto_slope_zero.1 (hasDerivAt_exp 0)).mono_left (nhdsGT_le_nhdsNE 0)
    simp only [zero_add, exp_zero, smul_eq_mul] at this
    exact this.congr fun x => by ring
  have e2 : Tendsto (fun x : ℝ => (exp x - 1 - x) / x ^ 2) (𝓝[>] 0) (𝓝 (1 / 2)) := by
    have key : ∀ x : ℝ, 0 < x → x ≤ 1 → |(exp x - 1 - x) / x ^ 2 - 1 / 2| ≤ x := fun x hx h1 => by
      have := exp_bound' hx.le h1 (n := 3) (by norm_num)
      have low := quadratic_le_exp_of_nonneg hx.le
      simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at this
      norm_num at this
      have p : 0 < x ^ 2 := by positivity
      have e : (exp x - 1 - x) / x ^ 2 - 1 / 2 = (exp x - 1 - x - x ^ 2 / 2) / x ^ 2 := by field_simp
      rw [e, abs_of_nonneg (div_nonneg (by linarith) p.le), div_le_iff₀ p]
      have : 0 ≤ x ^ 3 := by positivity
      nlinarith
    have t : Tendsto (fun x : ℝ => x) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
    rw [tendsto_iff_norm_sub_tendsto_zero]
    refine squeeze_zero' (Eventually.of_forall fun x => norm_nonneg _) ?_ t
    filter_upwards [Ioo_mem_nhdsGT (zero_lt_one' ℝ)] with x hx
    exact key x hx.1 hx.2.le
  have scale : Tendsto (fun l : ℝ => l * w) (𝓝[>] 0) (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨by
    have : Continuous fun l : ℝ => l * w := by fun_prop
    simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0)), by filter_upwards [self_mem_nhdsWithin] with l hl using mul_pos hl hw⟩
  have lim := (((e2.div e1 one_ne_zero).const_mul (-w)).comp scale)
  rw [show -w * (1 / 2 / 1) = -(w / 2) by ring] at lim
  refine lim.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with l hl
  have l0 : 0 < l := hl
  have q : 0 < exp (l * w) - 1 := sub_pos.2 (one_lt_exp_iff.2 (mul_pos l0 hw))
  simp only [Function.comp, Pi.div_apply, pull]
  generalize exp (l * w) - 1 = Z at q ⊢
  field_simp; ring

lemma pull_far {w : ℝ} (hw : 0 < w) : Tendsto (pull w) atTop (𝓝 0) :=
  tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right _ _ (tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const hw)))

/-! ## The rows -/

/-- What is known of a unit, in `y`; a range without an end has `⊤`. -/
inductive WSeen where
  | at (y : ℝ)
  | range (p : ℝ) (q : WithTop ℝ)

structure WRow where
  seen : WSeen
  n : ℝ

/-- The end of the window. -/
abbrev End := WithTop ℝ

/-- The width up to an end, as it takes part in the slope: 0 where there is none. -/
noncomputable def endPull (p : ℝ) : End → ℝ → ℝ
  | ⊤ => fun _ => 0
  | (q : ℝ) => pull (q - p)

/-- The log of the chance `1 - exp (- l (q - p))`. -/
noncomputable def endLog (p : ℝ) : End → ℝ → ℝ
  | ⊤ => fun _ => 0
  | (q : ℝ) => fun l => log (1 - exp (-(l * (q - p))))

/-- The log of the density in `y`, or of the chance, of what is known, given the window from `a` to `b`. -/
noncomputable def rowValue (a : ℝ) (b : End) (r : WRow) (l : ℝ) : ℝ := match r.seen with
  | .at y => log l - l * (y - a) - endLog a b l
  | .range p q => -(l * (p - a)) + endLog p q l - endLog a b l

noncomputable def rowSlope (a : ℝ) (b : End) (r : WRow) (l : ℝ) : ℝ := match r.seen with
  | .at y => 1 / l - (y - a) - endPull a b l
  | .range p q => -(p - a) + endPull p q l - endPull a b l

/-- A weight above 0, and all in the window. -/
def WRow.Legal (a : ℝ) (b : End) (r : WRow) : Prop := 0 < r.n ∧ match r.seen with
  | .at y => a ≤ y ∧ (y : End) ≤ b
  | .range p q => a ≤ p ∧ (p : End) < q ∧ q ≤ b

/-- The row has a finite end before the window's, or is a failure at a known `y`. -/
def WRow.Tells (b : End) (r : WRow) : Prop := match r.seen with
  | .at _ => True
  | .range _ q => q < ⊤ ∧ q < b

/-- The row begins after the window does. -/
def WRow.Later (a : ℝ) (r : WRow) : Prop := match r.seen with
  | .at y => a < y
  | .range p _ => a < p

variable {a : ℝ} {b : End} {rows : List WRow}

lemma endLog_deriv {p : ℝ} {q : End} (h : (p : End) < q) {l : ℝ} (hl : 0 < l) : HasDerivAt (endLog p q) (endPull p q l) l := by
  induction q using WithTop.recTopCoe with
  | top => exact hasDerivAt_const l (0:ℝ)
  | coe q => exact pull_deriv (sub_pos.2 (WithTop.coe_lt_coe.1 h)) hl

lemma rowValue_deriv {r : WRow} (hab : (a : End) < b) (h : r.Legal a b) {l : ℝ} (hl : 0 < l) : HasDerivAt (rowValue a b r) (rowSlope a b r l) l := by
  have lin : ∀ c : ℝ, HasDerivAt (fun l => l * c) c l := fun c => by simpa using (hasDerivAt_id l).mul_const c
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y => exact (((hasDerivAt_log hl.ne').sub (lin _)).sub (endLog_deriv hab hl)).congr_deriv (by simp [rowSlope])
  | range p q => exact ((lin _).neg.add (endLog_deriv h.2.1 hl)).sub (endLog_deriv hab hl)

/-- Two ranges, one in the other. -/
lemma endPull_gap {p : ℝ} {q : End} (hap : a ≤ p) (hpq : (p : End) < q) (hqb : q ≤ b) : AntitoneOn (fun l => endPull p q l - endPull a b l) (Ioi 0) ∧ (q < ⊤ → (a < p ∨ q < b) → StrictAntiOn (fun l => endPull p q l - endPull a b l) (Ioi 0)) := by
  induction q using WithTop.recTopCoe with
  | top =>
    have hb : b = ⊤ := top_le_iff.1 hqb
    subst hb
    exact ⟨fun _ _ _ _ _ => le_rfl, fun h => (lt_irrefl _ h).elim⟩
  | coe q =>
    have hpq := WithTop.coe_lt_coe.1 hpq
    have w : 0 < q - p := sub_pos.2 hpq
    induction b using WithTop.recTopCoe with
    | top =>
      have : StrictAntiOn (fun l => endPull p (q : End) l - endPull a ⊤ l) (Ioi 0) := fun l hl l' hl' h => by
        have := pull_falls w hl hl' h
        simpa [endPull] using this
      exact ⟨this.antitoneOn, fun _ _ => this⟩
    | coe b =>
      have hqb := WithTop.coe_le_coe.1 hqb
      by_cases hs : q - p < b - a
      · exact ⟨(pull_gap_falls w hs).antitoneOn, fun _ _ => pull_gap_falls w hs⟩
      · have e1 : p = a := by linarith
        have e2 : q = b := by linarith
        subst e1; subst e2
        exact ⟨fun _ _ _ _ _ => by simp, fun _ h => by rcases h with h | h <;> exact (lt_irrefl _ h).elim⟩

lemma rowSlope_falls {r : WRow} (hab : (a : End) < b) (h : r.Legal a b) : AntitoneOn (rowSlope a b r) (Ioi 0) ∧ (r.Tells b → StrictAntiOn (rowSlope a b r) (Ioi 0)) := by
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y =>
    have st : StrictAntiOn (fun l => 1 / l - endPull a b l) (Ioi 0) := by
      induction b using WithTop.recTopCoe with
      | top => exact fun l hl l' _ hlt => by simpa [endPull] using one_div_lt_one_div_of_lt hl hlt
      | coe b => exact one_over_gap_falls (sub_pos.2 (WithTop.coe_lt_coe.1 hab))
    have : StrictAntiOn (rowSlope a b ⟨.at y, n⟩) (Ioi 0) := fun l hl l' hl' hlt => by
      have := st hl hl' hlt
      simp only [rowSlope] at this ⊢; linarith
    exact ⟨this.antitoneOn, fun _ => this⟩
  | range p q =>
    obtain ⟨g1, g2⟩ := endPull_gap h.1 h.2.1 h.2.2
    refine ⟨fun l hl l' hl' hlt => ?_, fun ht l hl l' hl' hlt => ?_⟩
    · have := g1 hl hl' hlt; simp only [rowSlope] at this ⊢; linarith
    · have := g2 ht.1 (Or.inr ht.2) hl hl' hlt; simp only [rowSlope] at this ⊢; linarith

/-- The log-likelihood given the window, and its slope. -/
noncomputable def value (a : ℝ) (b : End) (rows : List WRow) (l : ℝ) : ℝ := (rows.map fun r => r.n * rowValue a b r l).sum
noncomputable def slope (a : ℝ) (b : End) (rows : List WRow) (l : ℝ) : ℝ := (rows.map fun r => r.n * rowSlope a b r l).sum

lemma endPull_far {p : ℝ} {q : End} (h : (p : End) < q) : Tendsto (endPull p q) atTop (𝓝 0) := by
  induction q using WithTop.recTopCoe with
  | top => exact tendsto_const_nhds
  | coe q => exact pull_far (sub_pos.2 (WithTop.coe_lt_coe.1 h))

/-- Where a row begins. -/
def WRow.start (r : WRow) : ℝ := match r.seen with | .at y => y | .range p _ => p

lemma rowSlope_far {r : WRow} (hab : (a : End) < b) (h : r.Legal a b) : Tendsto (rowSlope a b r) atTop (𝓝 (-(r.start - a))) := by
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y =>
    have := ((tendsto_const_nhds.div_atTop tendsto_id : Tendsto (fun l : ℝ => 1 / l) atTop (𝓝 0)).sub_const (y - a)).sub (endPull_far hab)
    rw [zero_sub, sub_zero] at this; exact this
  | range p q =>
    have := ((endPull_far h.2.1).const_add (-(p - a))).sub (endPull_far hab)
    rw [add_zero, sub_zero] at this; exact this

lemma sum_tendsto {l : Filter ℝ} {G : WRow → ℝ → ℝ} {c : WRow → ℝ} (h : ∀ r ∈ rows, Tendsto (G r) l (𝓝 (c r))) : Tendsto (fun x => (rows.map fun r => r.n * G r x).sum) l (𝓝 (rows.map fun r => r.n * c r).sum) := by
  induction rows with
  | nil => simpa using tendsto_const_nhds
  | cons r k ih => simp only [List.map_cons, List.sum_cons]; exact ((h r (by simp)).const_mul r.n).add (ih fun q hq => h q (by simp [hq]))

theorem window_falls (hab : (a : End) < b) (h : ∀ r ∈ rows, r.Legal a b) (ht : ∃ r ∈ rows, r.Tells b) (hs : ∃ r ∈ rows, r.Later a) : Falls (value a b rows) (slope a b rows) where
  slope l hl := by
    unfold value slope
    clear ht hs
    induction rows with
    | nil => simpa using hasDerivAt_const l (0:ℝ)
    | cons r k ih =>
      simp only [List.map_cons, List.sum_cons]
      exact ((rowValue_deriv hab (h r (by simp)) hl).const_mul r.n).add (ih fun q hq => h q (by simp [hq]))
  falls l hl l' hl' hlt := by
    obtain ⟨r, m, hr⟩ := ht
    exact List.sum_lt_sum _ _ (fun q hq => mul_le_mul_of_nonneg_left ((rowSlope_falls hab (h q hq)).1 hl hl' hlt.le) (h q hq).1.le) ⟨r, m, mul_lt_mul_of_pos_left ((rowSlope_falls hab (h r m)).2 hr hl hl' hlt) (h r m).1⟩
  far := by
    have lim := sum_tendsto (rows := rows) fun r m => rowSlope_far hab (h r m)
    have neg : (rows.map fun r => r.n * -(r.start - a)).sum < 0 := by
      obtain ⟨r, m, hr⟩ := hs
      have start : ∀ q ∈ rows, a ≤ q.start := fun q hq => by
        have := (h q hq).2
        obtain ⟨seen, n⟩ := q
        cases seen <;> exact this.1
      have hr : a < r.start := by obtain ⟨seen, n⟩ := r; cases seen <;> exact hr
      have := List.sum_lt_sum (l := rows) (g := fun _ => (0:ℝ)) (fun r => r.n * -(r.start - a)) (fun q hq => mul_nonpos_of_nonneg_of_nonpos (h q hq).1.le (by linarith [start q hq])) ⟨r, m, mul_neg_of_pos_of_neg (h r m).1 (by linarith)⟩
      simpa using this
    obtain ⟨l, h1, h2⟩ := ((lim.eventually (gt_mem_nhds neg)).and (eventually_gt_atTop 0)).exists
    exact ⟨l, h2, h1⟩

lemma slope_continuous (hab : (a : End) < b) (h : ∀ r ∈ rows, r.Legal a b) : ContinuousOn (slope a b rows) (Ioi 0) := by
  have cp : ∀ {p : ℝ} {q : End}, (p : End) < q → ContinuousOn (endPull p q) (Ioi 0) := fun {p q} hq => by
    induction q using WithTop.recTopCoe with
    | top => exact continuousOn_const
    | coe q => exact fun l hl => (pull_slope (sub_pos.2 (WithTop.coe_lt_coe.1 hq)) hl).continuousAt.continuousWithinAt
  have one : ∀ r ∈ rows, ContinuousOn (rowSlope a b r) (Ioi 0) := fun r m => by
    have hr := (h r m).2
    obtain ⟨seen, n⟩ := r
    cases seen with
    | «at» y => exact ((continuousOn_const.div continuousOn_id fun l hl => ne_of_gt hl).sub continuousOn_const).sub (cp hab)
    | range p q => exact (continuousOn_const.add (cp hr.2.1)).sub (cp hab)
  exact fun l hl => sum_tendsto fun r m => one r m l hl

/-- **Theorem 25** of other_measures.rst, one peak at most. -/
theorem window_only_top (hab : (a : End) < b) (h : ∀ r ∈ rows, r.Legal a b) (ht : ∃ r ∈ rows, r.Tells b) (hs : ∃ r ∈ rows, r.Later a) {l l' : ℝ} (h1 : IsTopOf (value a b rows) (Ioi 0) l) (h2 : IsTopOf (value a b rows) (Ioi 0) l') : l = l' := by
  have hc := (window_falls hab h ht hs).concave
  exact GeneralBest.highest_unique hc (GeneralBest.highest_of_top hc.concaveOn h1) (GeneralBest.highest_of_top hc.concaveOn h2)

/-- **Theorem 25** of other_measures.rst, a window without an end: there is exactly one best answer. -/
theorem window_one_best (h : ∀ r ∈ rows, r.Legal a ⊤) (ht : ∃ r ∈ rows, r.Tells ⊤) (hs : ∃ r ∈ rows, r.Later a) : ∃! l, Highest (value a ⊤ rows) (Ioi 0) l := by
  have F := window_falls (WithTop.coe_lt_top a) h ht hs
  refine F.unique (F.best (slope_continuous (WithTop.coe_lt_top a) h) ?_)
  -- as the rate goes to 0 the slope grows without limit
  have below : ∀ r ∈ rows, ∃ C : ℝ, ∀ᶠ l in 𝓝[>] (0:ℝ), C ≤ rowSlope a ⊤ r l := fun r m => by
    have hr := (h r m).2
    obtain ⟨seen, n⟩ := r
    cases seen with
    | «at» y => exact ⟨-(y - a), by filter_upwards [self_mem_nhdsWithin] with l hl; have : 0 < 1 / l := one_div_pos.2 hl; simp only [rowSlope, endPull]; linarith⟩
    | range p q =>
      refine ⟨-(p - a), ?_⟩
      filter_upwards [self_mem_nhdsWithin] with l hl
      have : 0 ≤ endPull p q l := by
        have h2 := hr.2.1
        induction q using WithTop.recTopCoe with
        | top => exact le_rfl
        | coe q => exact (pull_pos (sub_pos.2 (WithTop.coe_lt_coe.1 h2)) hl).le
      have e : endPull a ⊤ l = 0 := rfl
      simp only [rowSlope, e]; linarith
  have grows : ∀ r ∈ rows, r.Tells ⊤ → Tendsto (rowSlope a ⊤ r) (𝓝[>] 0) atTop := fun r m hr => by
    have hl := (h r m).2
    obtain ⟨seen, n⟩ := r
    have inv : Tendsto (fun l : ℝ => 1 / l) (𝓝[>] 0) atTop := by simpa using tendsto_inv_nhdsGT_zero (𝕜 := ℝ)
    cases seen with
    | «at» y =>
      have := tendsto_atTop_add_const_right _ (-(y - a)) inv
      exact this.congr fun l => by simp only [rowSlope, endPull]; ring
    | range p q =>
      obtain ⟨q, rfl⟩ := WithTop.ne_top_iff_exists.1 hr.1.ne
      have z := pull_zero (sub_pos.2 (WithTop.coe_lt_coe.1 hl.2.1))
      have := inv.atTop_add (z.add_const (-(p - a)))
      exact this.congr fun l => by simp only [rowSlope, endPull]; ring
  have tot : Tendsto (slope a ⊤ rows) (𝓝[>] 0) atTop := by
    unfold slope
    clear F hs
    induction rows with
    | nil => simp at ht
    | cons r k ih =>
      simp only [List.map_cons, List.sum_cons]
      have low : ∀ k : List WRow, (∀ q ∈ k, q.Legal a ⊤) → (∀ q ∈ k, ∃ C : ℝ, ∀ᶠ l in 𝓝[>] (0:ℝ), C ≤ rowSlope a ⊤ q l) → ∃ C : ℝ, ∀ᶠ l in 𝓝[>] (0:ℝ), C ≤ (k.map fun r => r.n * rowSlope a ⊤ r l).sum := fun k => by
        induction k with
        | nil => exact fun _ _ => ⟨0, by simp⟩
        | cons q k ih =>
          intro hL hB
          obtain ⟨C, hC⟩ := ih (fun p hp => hL p (by simp [hp])) fun p hp => hB p (by simp [hp])
          obtain ⟨C', hC'⟩ := hB q (by simp)
          refine ⟨q.n * C' + C, ?_⟩
          filter_upwards [hC, hC'] with l h1 h2
          simp only [List.map_cons, List.sum_cons]
          exact add_le_add (mul_le_mul_of_nonneg_left h2 (hL q (by simp)).1.le) h1
      obtain ⟨q, m, hq⟩ := ht
      rcases List.mem_cons.1 m with rfl | m
      · obtain ⟨C, hC⟩ := low k (fun p hp => h p (by simp [hp])) fun p hp => below p (by simp [hp])
        refine tendsto_atTop_mono' _ ?_ (tendsto_atTop_add_const_right _ C ((grows q (by simp) hq).const_mul_atTop (h q (by simp)).1))
        filter_upwards [hC] with l h1 using (add_le_add_iff_left _).2 h1
      · obtain ⟨C, hC⟩ := below r (by simp)
        refine tendsto_atTop_mono' _ ?_ (tendsto_atTop_add_const_left _ (r.n * C) (ih (fun p hp => h p (by simp [hp])) ⟨q, m, hq⟩ (fun p hp => below p (by simp [hp])) fun p hp => grows p (by simp [hp])))
        filter_upwards [hC] with l h1 using (add_le_add_iff_right _).2 (mul_le_mul_of_nonneg_left h1 (h r (by simp)).1.le)
  obtain ⟨l, h1, h2⟩ := ((tot.eventually (eventually_gt_atTop 0)).and self_mem_nhdsWithin).exists
  exact ⟨l, h2, h1⟩

/-- The middle of the range of `y` that a row allows, in a window that ends at `b`. -/
noncomputable def WRow.middle (b : ℝ) (r : WRow) : ℝ := match r.seen with
  | .at y => y
  | .range p q => (p + q.untopD b) / 2

/-- **Theorem 25** of other_measures.rst, a window with an end: there is exactly one best answer if the mean, by weight, of the middles of the rows is below the middle of the window, and none otherwise. -/
theorem window_best_iff {b : ℝ} (hab : a < b) (h : ∀ r ∈ rows, r.Legal a (b : End)) (ht : ∃ r ∈ rows, r.Tells (b : End)) (hs : ∃ r ∈ rows, r.Later a) :
    ((rows.map fun r => r.n * r.middle b).sum / (rows.map fun r => r.n).sum < (a + b) / 2 → ∃! l, Highest (value a (b : End) rows) (Ioi 0) l) ∧
      ((a + b) / 2 ≤ (rows.map fun r => r.n * r.middle b).sum / (rows.map fun r => r.n).sum → ¬∃ l, Highest (value a (b : End) rows) (Ioi 0) l) := by
  have hab' : (a : End) < (b : End) := WithTop.coe_lt_coe.2 hab
  have F := window_falls hab' h ht hs
  -- the slope at 0
  have start : ∀ r ∈ rows, Tendsto (rowSlope a (b : End) r) (𝓝[>] 0) (𝓝 ((a + b) / 2 - r.middle b)) := fun r m => by
    have hr := (h r m).2
    have zW := pull_zero (sub_pos.2 hab)
    obtain ⟨seen, n⟩ := r
    cases seen with
    | «at» y =>
      have := zW.neg.sub_const (y - a)
      rw [show -(-((b - a) / 2)) - (y - a) = (a + b) / 2 - y by ring] at this
      exact this.congr fun l => by simp only [rowSlope, endPull]; ring
    | range p q =>
      have hq : q ≠ ⊤ := ne_top_of_le_ne_top (WithTop.coe_ne_top) hr.2.2
      obtain ⟨q, rfl⟩ := WithTop.ne_top_iff_exists.1 hq
      have := ((pull_zero (sub_pos.2 (WithTop.coe_lt_coe.1 hr.2.1))).sub zW).add_const (-(p - a))
      rw [show -((q - p) / 2) - -((b - a) / 2) + -(p - a) = (a + b) / 2 - (p + q) / 2 by ring] at this
      exact this.congr fun l => by simp only [rowSlope, endPull]; ring
  have lim := sum_tendsto start
  have N : 0 < (rows.map fun r => r.n).sum := by
    obtain ⟨r, m, -⟩ := ht
    exact List.sum_pos _ (by simpa using fun r m => (h r m).1) (by simpa using List.ne_nil_of_mem m)
  have e : (rows.map fun r => r.n * ((a + b) / 2 - r.middle b)).sum = (a + b) / 2 * (rows.map fun r => r.n).sum - (rows.map fun r => r.n * r.middle b).sum := by
    clear N lim start F ht hs h
    induction rows with
    | nil => simp
    | cons r k ih => simp only [List.map_cons, List.sum_cons, ih]; ring
  rw [e] at lim
  constructor
  · intro hm
    rw [div_lt_iff₀ N] at hm
    refine F.unique (F.best (slope_continuous hab' h) ?_)
    obtain ⟨l, h1, h2⟩ := ((lim.eventually (lt_mem_nhds (sub_pos.2 hm))).and self_mem_nhdsWithin).exists
    exact ⟨l, h2, h1⟩
  · intro hm
    rw [le_div_iff₀ N] at hm
    refine F.none fun l hl => ?_
    refine le_trans ?_ (sub_nonpos.2 hm)
    refine ge_of_tendsto lim ?_
    filter_upwards [Ioo_mem_nhdsGT hl] with l' h'
    exact (F.falls h'.1 hl h'.2).le

end Surpyval.OtherMeasuresWindow

#print axioms Surpyval.OtherMeasuresWindow.window_only_top
#print axioms Surpyval.OtherMeasuresWindow.window_one_best
#print axioms Surpyval.OtherMeasuresWindow.window_best_iff
