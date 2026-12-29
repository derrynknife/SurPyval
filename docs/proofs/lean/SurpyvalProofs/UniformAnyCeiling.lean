import SurpyvalProofs.UniformAnyCells

/-!
# The Uniform for any data: a ceiling over a figure

**Theorem 7** of `docs/proofs/uniform_any.rst`, in `(u, v)`. A row adds `w * (log N - log D)`, `N = rowValue P row` for what is known and `D = windowValue P row` for its window (formula (3), `log_lik_line`).

* `Slope c row ν`: `ν` is the slope of the formula of `N` that holds at `c`, either of them where two do. `touch` is the straight function that touches `log N` at `c` from above.
* `uniform_ceiling`: over a figure with the corners `V` the log-likelihood is at most the sum over the parts of `G` of the greatest value at a corner. Units in no part must be ranges. (`uniform_ceiling_one`: one part.)
* `box_mem`: the laws with `a₁ ≤ a ≤ a₂`, `b₁ ≤ b ≤ b₂` lie in the figure of their four corners. So the ceiling holds for a box (`uniform_box_ceiling`).
* `high_past`, `low_past`: on such a box an end at `b₂` or later is as good as none, and a start at `a₁` or before.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyCeiling

open UniformAnyDefinitions UniformAnyLines UniformAnyNoWindows UniformAnyOneAge

/-! ## Formula (3) -/

/-- `D`: formula (1) for the window. -/
def windowValue (P : ℝ × ℝ) (row : Row) : ℝ := mass P row.t row.r

/-- What a row adds. -/
noncomputable def rowTerm (P : ℝ × ℝ) (row : Row) : ℝ := row.w * (log (rowValue P row) - log (windowValue P row))

/-- Formula (3). -/
noncomputable def lineSum (rows : List Row) (P : ℝ × ℝ) : ℝ := (rows.map (rowTerm P)).sum

/-- Every row and its window has a chance above 0. -/
def Live (rows : List Row) (P : ℝ × ℝ) : Prop := ∀ row ∈ rows, 0 < rowValue P row ∧ 0 < windowValue P row

variable {rows : List Row} {P Q c : ℝ × ℝ} {a b : ℝ}

/-- **Formula (3)** of uniform_any.rst. Where the data are possible, the log-likelihood is the sum of the weights times `log N - log D`, and all `N` and `D` are above 0. -/
theorem log_lik_line (hl : ∀ row ∈ rows, row.Legal) (hab : a < b) (h : 0 < lik rows a b) :
    Live rows (lineOf a b) ∧ log (lik rows a b) = lineSum rows (lineOf a b) := by
  have hr := UniformAnyRunning.share_pos_of hl hab h
  have each : ∀ row ∈ rows, (0 < rowValue (lineOf a b) row ∧ 0 < windowValue (lineOf a b) row) ∧ row.share a b = rowValue (lineOf a b) row / windowValue (lineOf a b) row := by
    intro row hrow
    have h1 := hr row hrow
    have hD : 0 < chance a b row.t row.r := by
      refine (chance_nonneg hab _ _).lt_of_ne fun h2 => ?_
      rw [Row.share, ← h2, div_zero] at h1; exact lt_irrefl _ h1
    have hD' : chance a b row.t row.r = windowValue (lineOf a b) row := by
      rw [chance_eq_mass hab] at hD ⊢
      exact max_eq_right ((lt_max_iff.1 hD).resolve_left (lt_irrefl _)).le
    have hN : 0 < row.seenChance a b := (div_pos_iff_of_pos_right hD).1 h1
    have hN' : row.seenChance a b = rowValue (lineOf a b) row := by
      obtain ⟨seen, t, r, w⟩ := row
      cases seen with
      | failedAt x =>
        change 0 < dens a b x at hN
        show dens a b x = 1 / (b - a)
        unfold dens at hN ⊢
        split_ifs at hN ⊢ with h3
        · rfl
        · exact absurd hN (lt_irrefl _)
      | within s e =>
        change 0 < chance a b s e at hN
        show chance a b s e = mass _ s e
        rw [chance_eq_mass hab] at hN ⊢
        exact max_eq_right ((lt_max_iff.1 hN).resolve_left (lt_irrefl _)).le
    exact ⟨⟨hN' ▸ hN, hD' ▸ hD⟩, by rw [Row.share, hN', hD']⟩
  refine ⟨fun row hrow => (each row hrow).1, ?_⟩
  rw [(log_lik_share hr).2, lineSum]
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  obtain ⟨⟨h1, h2⟩, h3⟩ := each row hrow
  rw [h3, log_div h1.ne' h2.ne', rowTerm]

/-! ## Slopes and tangents -/

/-- A slope of the share failed by `e`, at `c`. -/
def HighSlope (c : ℝ × ℝ) (e : WithTop ℝ) (ν : ℝ × ℝ) : Prop :=
  match e with
  | ⊤ => ν = 0
  | (x : ℝ) => (1 ≤ height c x ∧ ν = 0) ∨ (height c x ≤ 1 ∧ ν = (x, 1))

/-- A slope of the share failed by `s`, at `c`. -/
def LowSlope (c : ℝ × ℝ) (s : WithBot ℝ) (ν : ℝ × ℝ) : Prop :=
  match s with
  | ⊥ => ν = 0
  | (x : ℝ) => (height c x ≤ 0 ∧ ν = 0) ∨ (0 ≤ height c x ∧ ν = (x, 1))

/-- The slope of the formula of `N` that holds at `c`. -/
def Slope (c : ℝ × ℝ) (row : Row) (ν : ℝ × ℝ) : Prop :=
  match row.seen with
  | .failedAt _ => ν = (1, 0)
  | .within s e => ∃ ν₁ ν₂, HighSlope c e ν₁ ∧ LowSlope c s ν₂ ∧ ν = ν₁ - ν₂

/-- `ν · P`. -/
def dot (ν P : ℝ × ℝ) : ℝ := ν.1 * P.1 + ν.2 * P.2

lemma dot_comb (ν P Q : ℝ × ℝ) (p q : ℝ) : dot ν (p • P + q • Q) = p * dot ν P + q * dot ν Q := by
  simp only [dot, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

lemma high_below {e : WithTop ℝ} {ν : ℝ × ℝ} (h : HighSlope c e ν) (P : ℝ × ℝ) : high P e ≤ high c e + (dot ν P - dot ν c) := by
  induction e with
  | top => obtain rfl : ν = 0 := h; simp [high, dot]
  | coe x =>
    show min 1 (height P x) ≤ min 1 (height c x) + _
    rcases h with ⟨h1, rfl⟩ | ⟨h1, rfl⟩
    · rw [min_eq_left h1]; simp [dot]
    · rw [min_eq_right h1]
      refine (min_le_right _ _).trans (le_of_eq ?_)
      simp only [dot, height]; ring

lemma low_above {s : WithBot ℝ} {ν : ℝ × ℝ} (h : LowSlope c s ν) (P : ℝ × ℝ) : low c s + (dot ν P - dot ν c) ≤ low P s := by
  induction s with
  | bot => obtain rfl : ν = 0 := h; simp [low, dot]
  | coe x =>
    show max 0 (height c x) + _ ≤ max 0 (height P x)
    rcases h with ⟨h1, rfl⟩ | ⟨h1, rfl⟩
    · rw [max_eq_left h1]; simp [dot]
    · rw [max_eq_right h1]
      refine le_trans (le_of_eq ?_) (le_max_right _ _)
      simp only [dot, height]; ring

/-- `N` is below its own formula at `c`. -/
lemma rowValue_below {row : Row} {ν : ℝ × ℝ} (h : Slope c row ν) (P : ℝ × ℝ) : rowValue P row ≤ rowValue c row + (dot ν P - dot ν c) := by
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x =>
    obtain rfl : ν = (1, 0) := h
    show P.1 ≤ c.1 + _
    simp [dot]
  | within s e =>
    obtain ⟨ν₁, ν₂, h1, h2, rfl⟩ := h
    have k1 := high_below h1 P
    have k2 := low_above h2 P
    have k3 : dot (ν₁ - ν₂) P - dot (ν₁ - ν₂) c = (dot ν₁ P - dot ν₁ c) - (dot ν₂ P - dot ν₂ c) := by
      simp only [dot, Prod.fst_sub, Prod.snd_sub]; ring
    show high P e - low P s ≤ high c e - low c s + _
    rw [k3]; linarith

/-- The straight function that touches `log N` at `c`. -/
noncomputable def touch (c ν : ℝ × ℝ) (row : Row) (P : ℝ × ℝ) : ℝ := log (rowValue c row) + (dot ν P - dot ν c) / rowValue c row

lemma log_le_touch {row : Row} {ν : ℝ × ℝ} (h : Slope c row ν) (hc : 0 < rowValue c row) (hP : 0 < rowValue P row) : log (rowValue P row) ≤ touch c ν row P := by
  have h1 := (UniformAnyThree.log_tangent hP hc).1
  have h2 := div_le_div_of_nonneg_right (sub_le_iff_le_add'.2 (rowValue_below h P)) hc.le
  unfold touch; linarith

/-! ## Convexity of the bound -/

lemma mix_pos {x y p q : ℝ} (hx : 0 < x) (hy : 0 < y) (hp : 0 ≤ p) (hq : 0 ≤ q) (hpq : p + q = 1) : 0 < p * x + q * y := by
  rcases hp.lt_or_eq with h | rfl
  · have := mul_pos h hx; have := mul_nonneg hq hy.le; linarith
  · have : q = 1 := by linarith
    simp [this, hy]

/-- The bound of a row, at `P`. -/
noncomputable def rowBound (c ν : ℝ × ℝ) (P : ℝ × ℝ) (row : Row) : ℝ := row.w * (touch c ν row P - log (windowValue P row))

lemma window_convex (row : Row) : Convex ℝ {P | 0 < windowValue P row} := fun P hP Q hQ _ _ hp hq hpq =>
  (mix_pos hP hQ hp hq hpq).trans_le (mass_concave P Q _ _ hp hq hpq)

lemma rowBound_convex {row : Row} (hw : 0 ≤ row.w) (c ν : ℝ × ℝ) : ConvexOn ℝ {P | 0 < windowValue P row} fun P => rowBound c ν P row := by
  refine ⟨window_convex row, fun P hP Q hQ p q hp hq hpq => ?_⟩
  have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hP) (mem_Ioi.2 hQ) hp hq hpq
  have h2 := log_le_log (mix_pos hP hQ hp hq hpq) (mass_concave P Q row.t row.r hp hq hpq)
  simp only [smul_eq_mul] at h1
  have h3 : touch c ν row (p • P + q • Q) = p * touch c ν row P + q * touch c ν row Q := by
    have hq' : q = 1 - p := by linarith
    unfold touch; rw [dot_comb, hq']; ring
  show row.w * (touch c ν row (p • P + q • Q) - log (windowValue (p • P + q • Q) row)) ≤ p * (row.w * _) + q * (row.w * _)
  have h4 : p * log (windowValue P row) + q * log (windowValue Q row) ≤ log (windowValue (p • P + q • Q) row) := h1.trans h2
  have := mul_le_mul_of_nonneg_left h4 hw
  rw [h3]; linarith

open Classical in
/-- The bounds of the rows that `S` picks, added up at `P`. -/
noncomputable def boundSum (rows : List Row) (S : Row → Prop) (c ν : Row → ℝ × ℝ) (P : ℝ × ℝ) : ℝ :=
  (rows.map fun row => if S row then rowBound (c row) (ν row) P row else 0).sum

lemma boundSum_convex {S : Row → Prop} {c ν : Row → ℝ × ℝ} {K : Set (ℝ × ℝ)} (hK : Convex ℝ K) (hw : ∀ row ∈ rows, 0 ≤ row.w)
    (hD : ∀ row ∈ rows, S row → ∀ P ∈ K, 0 < windowValue P row) : ConvexOn ℝ K (boundSum rows S c ν) := by
  unfold boundSum
  induction rows with
  | nil => simpa using convexOn_const (0:ℝ) hK
  | cons row l ih =>
    simp only [List.map_cons, List.sum_cons]
    refine ConvexOn.add ?_ (ih (fun q hq => hw q (by simp [hq])) fun q hq => hD q (by simp [hq]))
    by_cases hS : S row
    · simp only [hS, ite_true]
      exact (rowBound_convex (hw row (by simp)) _ _).subset (fun P hP => hD row (by simp) hS P hP) hK
    · simp only [hS, ite_false]; exact convexOn_const (0:ℝ) hK

/-- Windows with a chance above 0 at the corners have one all over the figure. -/
lemma window_pos_hull {V : Set (ℝ × ℝ)} {row : Row} (h : ∀ P ∈ V, 0 < windowValue P row) : ∀ P ∈ convexHull ℝ V, 0 < windowValue P row :=
  fun _ hP => convexHull_min (t := {P | 0 < windowValue P row}) (fun P hP => h P hP) (window_convex row) hP

/-! ## Theorem 7 -/

/-- A row with a weight not below 0; a range inside its window. -/
def Sound (row : Row) : Prop := 0 ≤ row.w ∧ ∀ s e, row.seen = .within s e → row.t ≤ s ∧ e ≤ row.r

lemma sound_of_legal {row : Row} (h : row.Legal) : Sound row := by
  refine ⟨h.1.le, fun s e hs => ?_⟩
  have := h.2
  rw [hs] at this
  exact ⟨this.1, this.2.1⟩

lemma high_mono (P : ℝ × ℝ) (hP : 0 ≤ P.1) {e e' : WithTop ℝ} (h : e ≤ e') : high P e ≤ high P e' := by
  induction e' with
  | top => exact high_le_one P e
  | coe x' =>
    induction e with
    | top => simp at h
    | coe x => exact min_le_min_left _ (height_mono hP (WithTop.coe_le_coe.1 h))

lemma low_mono (P : ℝ × ℝ) (hP : 0 ≤ P.1) {s s' : WithBot ℝ} (h : s ≤ s') : low P s ≤ low P s' := by
  induction s with
  | bot => exact low_nonneg P s'
  | coe x =>
    induction s' with
    | bot => simp at h
    | coe x' => exact max_le_max_left _ (height_mono hP (WithBot.coe_le_coe.1 h))

/-- A range adds at most 0. -/
lemma range_adds_nothing (hP : 0 ≤ P.1) {row : Row} (hs : Sound row) (hr : ∃ s e, row.seen = .within s e) (hN : 0 < rowValue P row) : rowTerm P row ≤ 0 := by
  obtain ⟨s, e, he⟩ := hr
  obtain ⟨h1, h2⟩ := hs.2 s e he
  refine mul_nonpos_of_nonneg_of_nonpos hs.1 (sub_nonpos.2 (log_le_log hN ?_))
  have : rowValue P row = mass P s e := by unfold rowValue; rw [he]
  rw [this, windowValue, mass, mass]
  exact sub_le_sub (high_mono P hP h2) (low_mono P hP h1)

lemma rowTerm_le_bound {row : Row} {ν : ℝ × ℝ} (hw : 0 ≤ row.w) (h : Slope c row ν) (hc : 0 < rowValue c row) (hP : 0 < rowValue P row) :
    rowTerm P row ≤ rowBound c ν P row :=
  mul_le_mul_of_nonneg_left (sub_le_sub_right (log_le_touch h hc hP) _) hw

lemma sum_fin_ite {k : ℕ} (o : Option (Fin k)) (x : ℝ) : (∑ i, if o = some i then x else 0) = if o = none then 0 else x := by
  cases o with
  | none => simp
  | some j => simp

/-- **Theorem 7** of uniform_any.rst. Let `part` put some of the units into parts, and let the others be ranges. Over the figure with the corners `V` the log-likelihood is at most the sum over the parts of the greatest of the values at the corners of the sum of `w * (l - log D)`,
where `l` touches `log N` at a point `c` with `N > 0` and all `D` of units in a part are above 0 at the corners. -/
theorem uniform_ceiling {k : ℕ} (hl : ∀ row ∈ rows, row.Legal) (part : Row → Option (Fin k)) (V : Finset (ℝ × ℝ)) (hV : V.Nonempty) (c ν : Row → ℝ × ℝ)
    (hout : ∀ row ∈ rows, part row = none → ∃ s e, row.seen = .within s e)
    (hc : ∀ row ∈ rows, part row ≠ none → 0 < rowValue (c row) row ∧ Slope (c row) row (ν row))
    (hD : ∀ row ∈ rows, part row ≠ none → ∀ P ∈ V, 0 < windowValue P row)
    (hab : a < b) (hin : lineOf a b ∈ convexHull ℝ (V : Set (ℝ × ℝ))) (hpos : 0 < lik rows a b) :
    log (lik rows a b) ≤ ∑ i, V.sup' hV (boundSum rows (fun row => part row = some i) c ν) := by
  obtain ⟨hlive, e⟩ := log_lik_line hl hab hpos
  set P := lineOf a b
  have hP : 0 ≤ P.1 := (lineOf_pos hab).le
  rw [e]
  have h1 : lineSum rows P ≤ ∑ i, boundSum rows (fun row => part row = some i) c ν P := by
    have swap : ∑ i, boundSum rows (fun row => part row = some i) c ν P = (rows.map fun row => if part row = none then 0 else rowBound (c row) (ν row) P row).sum := by
      unfold boundSum
      clear * -
      induction rows with
      | nil => simp
      | cons r l ih =>
        simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, ih]
        congr 1
        convert sum_fin_ite (part r) (rowBound (c r) (ν r) P r)
    rw [swap]
    refine List.sum_le_sum fun row hrow => ?_
    have hs := sound_of_legal (hl row hrow)
    by_cases hn : part row = none
    · simp only [hn, ite_true]; exact range_adds_nothing hP hs (hout row hrow hn) (hlive row hrow).1
    · simp only [hn, ite_false]
      obtain ⟨k1, k2⟩ := hc row hrow hn
      exact rowTerm_le_bound hs.1 k2 k1 (hlive row hrow).1
  refine h1.trans (Finset.sum_le_sum fun i _ => ?_)
  have hconv := boundSum_convex (rows := rows) (S := fun row => part row = some i) (c := c) (ν := ν) (convex_convexHull ℝ (V : Set (ℝ × ℝ))) (fun row hrow => (hl row hrow).1.le)
    fun row hrow hS => window_pos_hull fun P hP => hD row hrow (by rw [hS]; simp) P hP
  obtain ⟨Q, hQ, hle⟩ := hconv.exists_ge_of_mem_convexHull (subset_convexHull ℝ _) hin
  exact hle.trans (Finset.le_sup' _ hQ)

/-- **Theorem 7** of uniform_any.rst with one set `G` of units. -/
theorem uniform_ceiling_one (hl : ∀ row ∈ rows, row.Legal) (G : Row → Prop) (V : Finset (ℝ × ℝ)) (hV : V.Nonempty) (c ν : Row → ℝ × ℝ)
    (hout : ∀ row ∈ rows, ¬G row → ∃ s e, row.seen = .within s e)
    (hc : ∀ row ∈ rows, G row → 0 < rowValue (c row) row ∧ Slope (c row) row (ν row))
    (hD : ∀ row ∈ rows, G row → ∀ P ∈ V, 0 < windowValue P row)
    (hab : a < b) (hin : lineOf a b ∈ convexHull ℝ (V : Set (ℝ × ℝ))) (hpos : 0 < lik rows a b) :
    log (lik rows a b) ≤ V.sup' hV (boundSum rows G c ν) := by
  classical
  have := uniform_ceiling hl (fun row => if G row then some (0 : Fin 1) else none) V hV c ν (fun row hrow h => hout row hrow fun h' => by simp [h'] at h)
    (fun row hrow h => hc row hrow (by by_contra h'; simp [h'] at h)) (fun row hrow h => hD row hrow (by by_contra h'; simp [h'] at h)) hab hin hpos
  have e : boundSum rows (fun row => (if G row then some (0 : Fin 1) else none) = some 0) c ν = boundSum rows G c ν := by
    funext P
    unfold boundSum
    congr 1
    refine List.map_congr_left fun row _ => ?_
    by_cases h : G row <;> simp [h]
  rwa [Fin.sum_univ_one, e] at this

/-! ## Boxes -/

lemma move_start {a₁ a₂ a b : ℝ} (h1 : a₁ ≤ a) (h2 : a ≤ a₂) (h3 : a₂ < b) : lineOf a b ∈ segment ℝ (lineOf a₁ b) (lineOf a₂ b) := by
  rcases (h1.trans h2).lt_or_eq with h | h
  · have d1 : 0 < b - a₁ := by linarith
    have d2 : 0 < b - a₂ := by linarith
    have d : 0 < b - a := by linarith
    have d3 : 0 < a₂ - a₁ := by linarith
    refine ⟨(a₂ - a) * (b - a₁) / ((a₂ - a₁) * (b - a)), (a - a₁) * (b - a₂) / ((a₂ - a₁) * (b - a)), ?_, ?_, ?_, ?_⟩
    · exact div_nonneg (mul_nonneg (by linarith) d1.le) (by positivity)
    · exact div_nonneg (mul_nonneg (by linarith) d2.le) (by positivity)
    · field_simp; ring
    · ext
      · simp only [lineOf, Prod.fst_add, Prod.smul_fst, smul_eq_mul]; field_simp; ring
      · simp only [lineOf, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; field_simp; ring
  · obtain rfl : a = a₁ := le_antisymm (h ▸ h2) h1
    exact left_mem_segment ℝ _ _

lemma move_end {a b₁ b₂ b : ℝ} (h1 : b₁ ≤ b) (h2 : b ≤ b₂) (h3 : a < b₁) : lineOf a b ∈ segment ℝ (lineOf a b₁) (lineOf a b₂) := by
  rcases (h1.trans h2).lt_or_eq with h | h
  · have d1 : 0 < b₁ - a := by linarith
    have d2 : 0 < b₂ - a := by linarith
    have d : 0 < b - a := by linarith
    have d3 : 0 < b₂ - b₁ := by linarith
    refine ⟨(b₂ - b) * (b₁ - a) / ((b₂ - b₁) * (b - a)), (b - b₁) * (b₂ - a) / ((b₂ - b₁) * (b - a)), ?_, ?_, ?_, ?_⟩
    · exact div_nonneg (mul_nonneg (by linarith) d1.le) (by positivity)
    · exact div_nonneg (mul_nonneg (by linarith) d2.le) (by positivity)
    · field_simp; ring
    · ext
      · simp only [lineOf, Prod.fst_add, Prod.smul_fst, smul_eq_mul]; field_simp; ring
      · simp only [lineOf, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; field_simp; ring
  · obtain rfl : b = b₁ := le_antisymm (h ▸ h2) h1
    exact left_mem_segment ℝ _ _

/-- The four corners of a box. -/
noncomputable def boxCorners (a₁ a₂ b₁ b₂ : ℝ) : Finset (ℝ × ℝ) := {lineOf a₁ b₁, lineOf a₁ b₂, lineOf a₂ b₁, lineOf a₂ b₂}

/-- The laws of a box lie in the figure of its four corners. -/
theorem box_mem {a₁ a₂ b₁ b₂ a b : ℝ} (ha : a₁ ≤ a ∧ a ≤ a₂) (hb : b₁ ≤ b ∧ b ≤ b₂) (h : a₂ < b₁) :
    lineOf a b ∈ convexHull ℝ (boxCorners a₁ a₂ b₁ b₂ : Set (ℝ × ℝ)) := by
  have hs := convex_convexHull ℝ (boxCorners a₁ a₂ b₁ b₂ : Set (ℝ × ℝ))
  have cor : ∀ P ∈ boxCorners a₁ a₂ b₁ b₂, P ∈ convexHull ℝ (boxCorners a₁ a₂ b₁ b₂ : Set (ℝ × ℝ)) := fun P hP => subset_convexHull ℝ _ hP
  have h1 : lineOf a₁ b ∈ convexHull ℝ (boxCorners a₁ a₂ b₁ b₂ : Set (ℝ × ℝ)) :=
    hs.segment_subset (cor _ (by simp [boxCorners])) (cor _ (by simp [boxCorners])) (move_end hb.1 hb.2 (by linarith [ha.1, ha.2]))
  have h2 : lineOf a₂ b ∈ convexHull ℝ (boxCorners a₁ a₂ b₁ b₂ : Set (ℝ × ℝ)) :=
    hs.segment_subset (cor _ (by simp [boxCorners])) (cor _ (by simp [boxCorners])) (move_end hb.1 hb.2 h)
  exact hs.segment_subset h1 h2 (move_start ha.1 ha.2 (by linarith [hb.1]))

/-- **Theorem 7** of uniform_any.rst for a box: the ceiling with the greatest value at its own four corners. -/
theorem uniform_box_ceiling {a₁ a₂ b₁ b₂ : ℝ} (hl : ∀ row ∈ rows, row.Legal) (G : Row → Prop) (c ν : Row → ℝ × ℝ) (h : a₂ < b₁)
    (hout : ∀ row ∈ rows, ¬G row → ∃ s e, row.seen = .within s e)
    (hc : ∀ row ∈ rows, G row → 0 < rowValue (c row) row ∧ Slope (c row) row (ν row))
    (hD : ∀ row ∈ rows, G row → ∀ P ∈ boxCorners a₁ a₂ b₁ b₂, 0 < windowValue P row)
    (ha : a₁ ≤ a ∧ a ≤ a₂) (hb : b₁ ≤ b ∧ b ≤ b₂) (hpos : 0 < lik rows a b) :
    log (lik rows a b) ≤ (boxCorners a₁ a₂ b₁ b₂).sup' ⟨lineOf a₁ b₁, by simp [boxCorners]⟩ (boundSum rows G c ν) :=
  uniform_ceiling_one hl G _ _ c ν hout hc hD (by linarith [ha.2, hb.1]) (box_mem ha hb h) hpos

/-- *Between two ends.* An end at `b₂` or later is as good as none for `b ≤ b₂`. -/
theorem high_past {b₂ e : ℝ} (hab : a < b) (hb : b ≤ b₂) (he : b₂ ≤ e) : high (lineOf a b) (e : WithTop ℝ) = high (lineOf a b) ⊤ := by
  refine min_eq_left ?_
  rw [height_lineOf hab, one_le_div (sub_pos.2 hab)]; linarith

/-- *Between two ends.* A start at `a₁` or before is as good as none for `a ≥ a₁`. -/
theorem low_past {a₁ s : ℝ} (hab : a < b) (ha : a₁ ≤ a) (hs : s ≤ a₁) : low (lineOf a b) (s : WithBot ℝ) = low (lineOf a b) ⊥ := by
  refine max_eq_left ?_
  rw [height_lineOf hab]; exact div_nonpos_of_nonpos_of_nonneg (by linarith) (sub_pos.2 hab).le

end Surpyval.UniformAnyCeiling

#print axioms Surpyval.UniformAnyCeiling.log_lik_line
#print axioms Surpyval.UniformAnyCeiling.uniform_ceiling
#print axioms Surpyval.UniformAnyCeiling.uniform_ceiling_one
#print axioms Surpyval.UniformAnyCeiling.uniform_box_ceiling
#print axioms Surpyval.UniformAnyCeiling.high_past
#print axioms Surpyval.UniformAnyCeiling.low_past
