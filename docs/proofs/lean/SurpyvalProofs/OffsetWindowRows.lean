import SurpyvalProofs.OffsetHazards
import SurpyvalProofs.OffsetChartRows

/-!
# The best Weibull with an offset in windows: the rows, and the coordinates

What Theorems 11c to 11h of `docs/proofs/offsets_mixtures.rst` are about, in the page's own form, so the part to compare with the page.

* A `WindowRow` is a row `(l, p, q, r)` of the page with its weight `n`: a unit that is seen only if it fails after `l` and by `r`. `l` is `⊥` for a unit watched from the start,
  `r` is `⊤` for a window without an end. It failed at the known age `x` (`exact x`), or after `p` and by `q` (`range p q`; `p = ⊥` is no start, `q = ⊤` no end).
  A unit still running at `p` is the range from `p` to `r`.
* `exactTerm` and `rangeTerm` are the two formulas of the page's display on the rows, in the values `L, P, Q, R` of the cumulative hazard at `l, p, q, r`. `windowLogLik rows g H`
  is the log-likelihood for the log hazard `g` and the cumulative hazard `H`, and `weibullWindow rows gamma alpha beta` that of a Weibull with an offset.
* `chartWindow rows m u s a b` is the same in the page's coordinates: ages are `d = (t - m) / u`, and `H = e^(a + b y(d; s))`, `0` where `1 + s d ≤ 0`.
  `chart_is_weibull` and `weibull_is_chart` say that these are the Weibulls with an offset before `m`, but for the unit of the density.

`package_rows` says that `weibullWindow` is the log-likelihood `offsetLogLik` of `OffsetRows.lean`, which is that of the package, on rows that say the same.

`Real.log 0` is `0` in Lean and not minus infinity. For an offset before every age by which a unit is known to have failed (`Before`), no log is taken of `0`
(`range_is_chance`, `exact_hazard_pos`); what an offset at the first known age or after it does is in `OffsetWindowBest.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetWindow

/-! ## The rows -/

/-- What is known of a unit: it failed at the age `x`, or after `p` and by `q`. -/
inductive WindowSeen where
  /-- it failed at the age `x` -/
  | exact (x : ℝ)
  /-- it failed after `p` (`⊥`: no start) and by `q` (`⊤`: no end) -/
  | range (p : WithBot ℝ) (q : WithTop ℝ)

/-- One row: `n` units of which the same is known, each seen only if it fails after `l` and by `r`. -/
structure WindowRow where
  /-- the start of the window -/
  l : WithBot ℝ
  /-- what is known -/
  seen : WindowSeen
  /-- the end of the window -/
  r : WithTop ℝ
  /-- how many units, or a weight -/
  n : ℝ

/-- The rows of the page: a weight above `0`, `l < x ≤ r` for an exact one, and `l ≤ p < q ≤ r` for a range. -/
def WindowRow.Legal (row : WindowRow) : Prop :=
  0 < row.n ∧
    match row.seen with
    | .exact x => row.l < x ∧ (x : WithTop ℝ) ≤ row.r
    | .range p q => row.l ≤ p ∧ (∀ a b : ℝ, p = a → q = b → a < b) ∧ q ≤ row.r

/-- The age at which, or by which, the unit is known to have failed: `x` or `q`. -/
def WindowRow.known (row : WindowRow) : WithTop ℝ :=
  match row.seen with
  | .exact x => x
  | .range _ q => q

/-- The row says something: it is not the range that is its whole window. -/
def WindowRow.Says (row : WindowRow) : Prop :=
  match row.seen with
  | .exact _ => True
  | .range p q => ¬ (p = row.l ∧ q = row.r)

variable {ι : Type*} [Fintype ι]

/-- `e0` is the first known age: the least `x` or `q`. -/
def FirstKnown (rows : ι → WindowRow) (e0 : ℝ) : Prop := (∀ i, (e0 : WithTop ℝ) ≤ (rows i).known) ∧ ∃ i, (rows i).known = e0

/-- The offset `gamma` is before every `x` and `q`, so before the first known age. -/
def Before (rows : ι → WindowRow) (gamma : ℝ) : Prop := ∀ i, (gamma : WithTop ℝ) < (rows i).known

omit [Fintype ι] in
lemma before_iff {rows : ι → WindowRow} {e0 : ℝ} (h : FirstKnown rows e0) (gamma : ℝ) : Before rows gamma ↔ gamma < e0 := by
  constructor
  · intro hb
    obtain ⟨i, hi⟩ := h.2
    have := hb i
    rw [hi] at this
    exact WithTop.coe_lt_coe.mp this
  · exact fun hg i => (WithTop.coe_lt_coe.mpr hg).trans_le (h.1 i)

/-! ## The log-likelihood -/

/-- `log (1 - e^(-(Q - A)))`, which is `0` for `Q = ∞`. -/
noncomputable def logWithin (A : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (Q : ℝ) => log (1 - exp (-(Q - A)))

@[simp] lemma logWithin_top (A : ℝ) : logWithin A ⊤ = 0 := rfl
@[simp] lemma logWithin_coe (A Q : ℝ) : logWithin A (Q : WithTop ℝ) = log (1 - exp (-(Q - A))) := rfl

/-- What an exact row adds: `g` is the log hazard at its age, `X` the cumulative hazard there, `L` that at the start of the window and `R` at the end. -/
noncomputable def exactTerm (g X L : ℝ) (R : WithTop ℝ) : ℝ := g - (X - L) - logWithin L R

/-- What a range adds, in the values `L ≤ P < Q ≤ R` of the cumulative hazard. -/
noncomputable def rangeTerm (L P : ℝ) (Q R : WithTop ℝ) : ℝ := -(P - L) + logWithin P Q - logWithin L R

/-- The value of a cumulative hazard at the start of a window or range: `0` at `-∞`. -/
def atStart (H : ℝ → ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (t : ℝ) => H t

@[simp] lemma atStart_bot (H : ℝ → ℝ) : atStart H ⊥ = 0 := rfl
@[simp] lemma atStart_coe (H : ℝ → ℝ) (t : ℝ) : atStart H (t : WithBot ℝ) = H t := rfl

/-- What a row adds, its weight apart, for the log hazard `g` and the cumulative hazard `H`. -/
noncomputable def WindowRow.term (g H : ℝ → ℝ) (row : WindowRow) : ℝ :=
  match row.seen with
  | .exact x => exactTerm (g x) (H x) (atStart H row.l) (row.r.map H)
  | .range p q => rangeTerm (atStart H row.l) (atStart H p) (q.map H) (row.r.map H)

/-- The log-likelihood of the rows. -/
noncomputable def windowLogLik (rows : ι → WindowRow) (g H : ℝ → ℝ) : ℝ := ∑ i, (rows i).n * (rows i).term g H

/-- The log-likelihood of the Weibull with the offset `gamma`, the scale `alpha` and the shape `beta`: `H(t) = ((t - gamma)_+ / alpha) ^ beta`. -/
noncomputable def weibullWindow (rows : ι → WindowRow) (gamma alpha beta : ℝ) : ℝ :=
  windowLogLik rows (fun t => hazAt t gamma alpha beta) (offsetCum gamma alpha beta)

/-- The log-likelihoods of the Weibulls with an offset before the first known age and a shape of 1 or more. -/
def heights (rows : ι → WindowRow) : Set ℝ := {y | ∃ gamma alpha beta, Before rows gamma ∧ 0 < alpha ∧ 1 ≤ beta ∧ y = weibullWindow rows gamma alpha beta}

/-! ## The chances -/

/-- `e^(-Q)`, which is `0` for `Q = ∞`. -/
noncomputable def fade : WithTop ℝ → ℝ
  | ⊤ => 0
  | (Q : ℝ) => exp (-Q)

@[simp] lemma fade_top : fade ⊤ = 0 := rfl
@[simp] lemma fade_coe (Q : ℝ) : fade (Q : WithTop ℝ) = exp (-Q) := rfl

lemma fade_nonneg (Q : WithTop ℝ) : 0 ≤ fade Q := by induction Q <;> simp [exp_nonneg]

lemma fade_le {Q R : WithTop ℝ} (h : Q ≤ R) : fade R ≤ fade Q := by
  induction R with
  | top => simpa using fade_nonneg Q
  | coe R =>
    induction Q with
    | top => simp at h
    | coe Q => simpa using WithTop.coe_le_coe.mp h

lemma fade_lt {P : ℝ} {Q : WithTop ℝ} (h : (P : WithTop ℝ) < Q) : fade Q < exp (-P) := by
  induction Q with
  | top => simpa using exp_pos _
  | coe Q => simpa using WithTop.coe_lt_coe.mp h

/-- `log (1 - e^(-(Q - A)))` is the log of `1 - e^(-Q) / e^(-A)`. -/
lemma logWithin_eq (A : ℝ) (Q : WithTop ℝ) : logWithin A Q = log (1 - exp A * fade Q) := by
  induction Q with
  | top => simp
  | coe Q => simp only [logWithin_coe, fade_coe, ← exp_add]; congr 3; ring_nf

lemma logWithin_le_zero {A : ℝ} {Q : WithTop ℝ} (h : (A : WithTop ℝ) < Q) : logWithin A Q ≤ 0 := by
  have h1 := fade_lt h
  have h2 : 0 ≤ exp A * fade Q := mul_nonneg (exp_nonneg _) (fade_nonneg _)
  have h3 : exp A * fade Q < 1 := by
    have := mul_lt_mul_of_pos_left h1 (exp_pos A)
    rwa [← exp_add, add_neg_cancel, exp_zero] at this
  rw [logWithin_eq]
  exact log_nonpos (by linarith) (by linarith)

/-- The page's second formula for a range: the log of `(e^(-P) - e^(-Q)) / (e^(-L) - e^(-R))`. -/
lemma rangeTerm_eq {L P : ℝ} {Q R : WithTop ℝ} (hLP : L ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQR : Q ≤ R) :
    rangeTerm L P Q R = log ((exp (-P) - fade Q) / (exp (-L) - fade R)) := by
  have h1 := fade_lt hPQ
  have h2 : fade R < exp (-L) := fade_lt (((WithTop.coe_le_coe.mpr hLP).trans_lt hPQ).trans_le hQR)
  have e1 : 1 - exp P * fade Q = exp P * (exp (-P) - fade Q) := by rw [mul_sub, ← exp_add]; simp
  have e2 : 1 - exp L * fade R = exp L * (exp (-L) - fade R) := by rw [mul_sub, ← exp_add]; simp
  rw [rangeTerm, logWithin_eq, logWithin_eq, e1, e2, log_mul (exp_ne_zero _) (by linarith), log_mul (exp_ne_zero _) (by linarith), log_exp, log_exp,
    log_div (by linarith) (by linarith)]
  ring

/-- It is the log of a chance, so at most `0`. -/
lemma rangeTerm_le_zero {L P : ℝ} {Q R : WithTop ℝ} (hLP : L ≤ P) (hPQ : (P : WithTop ℝ) < Q) (hQR : Q ≤ R) : rangeTerm L P Q R ≤ 0 := by
  have h1 := fade_lt hPQ
  have h2 : fade R < exp (-L) := fade_lt (((WithTop.coe_le_coe.mpr hLP).trans_lt hPQ).trans_le hQR)
  have h3 := fade_le hQR
  have h4 : exp (-P) ≤ exp (-L) := exp_le_exp.mpr (by linarith)
  rw [rangeTerm_eq hLP hPQ hQR]
  refine log_nonpos (div_nonneg (by linarith) (by linarith)) ((div_le_one (by linarith)).mpr (by linarith))

/-! ## What a law does on a legal row -/

/-- `H` is a cumulative hazard that is `0` up to `gamma` and rises after it, as that of a Weibull with the offset `gamma`. -/
structure RisesFrom (H : ℝ → ℝ) (gamma : ℝ) : Prop where
  nonneg : ∀ t, 0 ≤ H t
  mono : ∀ s t, s ≤ t → H s ≤ H t
  strict : ∀ s t, s < t → gamma < t → H s < H t

lemma weibull_rises {gamma alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) : RisesFrom (offsetCum gamma alpha beta) gamma where
  nonneg := offsetCum_nonneg ha
  mono _ _ h := offsetCum_le ha hb h
  strict _ _ h ht := offsetCum_lt ha hb h ht

section

variable {H : ℝ → ℝ} {gamma : ℝ}

lemma RisesFrom.start_nonneg (h : RisesFrom H gamma) (t : WithBot ℝ) : 0 ≤ atStart H t := by
  induction t with
  | bot => exact le_rfl
  | coe t => exact h.nonneg t

lemma RisesFrom.pos (h : RisesFrom H gamma) {t : ℝ} (ht : gamma < t) : 0 < H t := (h.nonneg (gamma)).trans_lt (h.strict _ _ ht ht)

lemma RisesFrom.start_le (h : RisesFrom H gamma) {s t : WithBot ℝ} (hst : s ≤ t) : atStart H s ≤ atStart H t := by
  induction s with
  | bot => exact h.start_nonneg t
  | coe s =>
    induction t with
    | bot => simp at hst
    | coe t => exact h.mono _ _ (WithBot.coe_le_coe.mp hst)

lemma RisesFrom.start_lt (h : RisesFrom H gamma) {s : WithBot ℝ} {t : ℝ} (hst : s < t) (ht : gamma < t) : atStart H s < H t := by
  induction s with
  | bot => exact h.pos ht
  | coe s => exact h.strict _ _ (WithBot.coe_lt_coe.mp hst) ht

lemma RisesFrom.start_lt_end (h : RisesFrom H gamma) {s : WithBot ℝ} {t : WithTop ℝ} (hst : ∀ a b : ℝ, s = a → t = b → a < b) (ht : (gamma : WithTop ℝ) < t) :
    (atStart H s : WithTop ℝ) < t.map H := by
  induction t with
  | top => exact WithTop.coe_lt_top _
  | coe t =>
    refine WithTop.coe_lt_coe.mpr (h.start_lt ?_ (WithTop.coe_lt_coe.mp ht))
    induction s with
    | bot => exact WithBot.bot_lt_coe t
    | coe s => exact WithBot.coe_lt_coe.mpr (hst s t rfl rfl)

lemma RisesFrom.end_le (h : RisesFrom H gamma) {s t : WithTop ℝ} (hst : s ≤ t) : s.map H ≤ t.map H := by
  induction t with
  | top => exact le_top
  | coe t =>
    induction s with
    | top => simp at hst
    | coe s => exact WithTop.coe_le_coe.mpr (h.mono _ _ (WithTop.coe_le_coe.mp hst))

/-- The four numbers of a range are in order. -/
lemma RisesFrom.range_order (h : RisesFrom H gamma) {row : WindowRow} (hr : row.Legal) {p : WithBot ℝ} {q : WithTop ℝ} (e : row.seen = .range p q) (hg : (gamma : WithTop ℝ) < row.known) :
    atStart H row.l ≤ atStart H p ∧ (atStart H p : WithTop ℝ) < q.map H ∧ q.map H ≤ row.r.map H := by
  obtain ⟨-, h2⟩ := hr
  rw [e] at h2
  rw [WindowRow.known, e] at hg
  exact ⟨h.start_le h2.1, h.start_lt_end h2.2.1 hg, h.end_le h2.2.2⟩

/-- So are those of an exact row. -/
lemma RisesFrom.exact_order (h : RisesFrom H gamma) {row : WindowRow} (hr : row.Legal) {x : ℝ} (e : row.seen = .exact x) (hg : (gamma : WithTop ℝ) < row.known) :
    gamma < x ∧ atStart H row.l < H x ∧ (H x : WithTop ℝ) ≤ row.r.map H := by
  obtain ⟨-, h2⟩ := hr
  rw [e] at h2
  rw [WindowRow.known, e] at hg
  have hx : gamma < x := WithTop.coe_lt_coe.mp hg
  exact ⟨hx, h.start_lt h2.1 hx, h.end_le h2.2⟩

/-- A range adds the log of its chance, a number above `0` and at most `1`. -/
lemma range_is_chance (h : RisesFrom H gamma) {row : WindowRow} (hr : row.Legal) {p : WithBot ℝ} {q : WithTop ℝ} (e : row.seen = .range p q) (hg : (gamma : WithTop ℝ) < row.known)
    (g : ℝ → ℝ) : 0 < (exp (-atStart H p) - fade (q.map H)) / (exp (-atStart H row.l) - fade (row.r.map H)) ∧
      (exp (-atStart H p) - fade (q.map H)) / (exp (-atStart H row.l) - fade (row.r.map H)) ≤ 1 ∧
      row.term g H = log ((exp (-atStart H p) - fade (q.map H)) / (exp (-atStart H row.l) - fade (row.r.map H))) := by
  obtain ⟨h1, h2, h3⟩ := h.range_order hr e hg
  have k1 := fade_lt h2
  have k2 := fade_lt (((WithTop.coe_le_coe.mpr h1).trans_lt h2).trans_le h3)
  have k3 := fade_le h3
  have k4 : exp (-atStart H p) ≤ exp (-atStart H row.l) := exp_le_exp.mpr (by linarith)
  refine ⟨div_pos (by linarith) (by linarith), (div_le_one (by linarith)).mpr (by linarith), ?_⟩
  simp only [WindowRow.term, e]
  exact rangeTerm_eq h1 h2 h3

lemma range_le_zero (h : RisesFrom H gamma) {row : WindowRow} (hr : row.Legal) {p : WithBot ℝ} {q : WithTop ℝ} (e : row.seen = .range p q) (hg : (gamma : WithTop ℝ) < row.known)
    (g : ℝ → ℝ) : row.term g H ≤ 0 := by
  obtain ⟨h1, h2, h3⟩ := h.range_order hr e hg
  simp only [WindowRow.term, e]
  exact rangeTerm_le_zero h1 h2 h3

/-- The window of an exact row has a chance above `0`. -/
lemma exact_hazard_pos (h : RisesFrom H gamma) {row : WindowRow} (hr : row.Legal) {x : ℝ} (e : row.seen = .exact x) (hg : (gamma : WithTop ℝ) < row.known) :
    0 < exp (-atStart H row.l) - fade (row.r.map H) := by
  obtain ⟨-, h2, h3⟩ := h.exact_order hr e hg
  have := fade_lt ((WithTop.coe_lt_coe.mpr h2).trans_le h3)
  linarith

end

/-! ## The coordinates of the page -/

/-- The cumulative hazard at the age `d = (t - m) / u`: `e^(a + b y(d; s))`, with `y(d; s) = log(1 + s d) / s`, which is `d` at `s = 0` (`farAge`), and `0` where `1 + s d ≤ 0`. -/
noncomputable def chartCum (s a b d : ℝ) : ℝ := if 0 < 1 + s * d then exp (a + b * farAge s d) else 0

/-- The log hazard at the age `d`, for the unit `u` of age: `a + log b + c y(d; s)`, `c = b - s`. -/
noncomputable def chartHaz (s a b d : ℝ) : ℝ := a + log b + (b - s) * farAge s d

/-- The log-likelihood in the coordinates of the page, for a density in the unit `u`. -/
noncomputable def chartWindow (rows : ι → WindowRow) (m u s a b : ℝ) : ℝ :=
  windowLogLik rows (fun t => chartHaz s a b ((t - m) / u)) fun t => chartCum s a b ((t - m) / u)

/-- The weight of an exact row, and `0` for a range. -/
def WindowRow.exactWeight (row : WindowRow) : ℝ :=
  match row.seen with
  | .exact _ => row.n
  | .range _ _ => 0

/-- `N_x`, the count of the exact rows. -/
def exactCount (rows : ι → WindowRow) : ℝ := ∑ i, (rows i).exactWeight

lemma chartHaz_far {s d : ℝ} (h : 0 < 1 + s * d) (a b : ℝ) : chartHaz s a b d = a + log b + b * farAge s d - log (1 + s * d) := by
  unfold chartHaz farAge
  split_ifs with h0
  · subst h0; simp
  · field_simp
    ring

section Same

variable {m u s a b : ℝ}

lemma chartCum_is (hu : 0 < u) (hs : 0 < s) (hb : 0 < b) (t : ℝ) :
    chartCum s a b ((t - m) / u) = offsetCum (m - u / s) (u * farScale s a b) (b / s) t := by
  have h1 := farCum_is (x1 := 0) (a := a) hs hb ((t - m) / u)
  rw [farCum, sub_zero] at h1
  rw [chartCum, h1, offsetCum, offsetCum]
  congr 1
  have hA := farScale_pos hs a b
  have e : (t - m) / u - (0 - 1 / s) = (t - (m - u / s)) / u := by field_simp; ring
  have e2 : max ((t - (m - u / s)) / u) 0 = max (t - (m - u / s)) 0 / u := by
    have := max_div_div_right hu.le (t - (m - u / s)) 0
    rwa [zero_div] at this
  rw [e, e2, div_div]

lemma chartHaz_is (hu : 0 < u) (hs : 0 < s) (hb : 0 < b) {t : ℝ} (h : 0 < 1 + s * ((t - m) / u)) :
    chartHaz s a b ((t - m) / u) = hazAt t (m - u / s) (u * farScale s a b) (b / s) + log u := by
  have h1 := farHaz_is (x1 := 0) (a := a) hs hb (t := (t - m) / u) (by rwa [sub_zero])
  rw [farHaz, sub_zero] at h1
  rw [chartHaz_far h, h1, hazAt, hazAt]
  have hA := farScale_pos hs a b
  have e : (t - m) / u - (0 - 1 / s) = (t - (m - u / s)) / u := by field_simp; ring
  have e0 : t - (m - u / s) = (1 + s * ((t - m) / u)) * (u / s) := by field_simp; ring
  have hpos : 0 < t - (m - u / s) := by rw [e0]; positivity
  rw [e, div_div, ← log_mul (by positivity) hu.ne']
  congr 1
  field_simp

end Same

omit [Fintype ι] in
/-- The offset `m - u / s` is before an age exactly where `1 + s d > 0`. -/
lemma ahead_iff {m u s t : ℝ} (hu : 0 < u) (hs : 0 < s) : 0 < 1 + s * ((t - m) / u) ↔ m - u / s < t := by
  have e0 : t - (m - u / s) = (1 + s * ((t - m) / u)) * (u / s) := by field_simp; ring
  constructor
  · intro h; have : 0 < t - (m - u / s) := by rw [e0]; positivity
    linarith
  · intro h
    have h2 : 0 < (1 + s * ((t - m) / u)) * (u / s) := by rw [← e0]; linarith
    exact (pos_iff_pos_of_mul_pos h2).mpr (by positivity)

omit [Fintype ι] in
lemma WindowRow.term_congr {row : WindowRow} {g g' H H' : ℝ → ℝ} {k : ℝ} (hH : ∀ t, H t = H' t) (hg : ∀ x, row.seen = .exact x → g x = g' x + k) :
    row.n * row.term g H = row.n * row.term g' H' + row.exactWeight * k := by
  obtain rfl : H = H' := funext hH
  unfold WindowRow.term WindowRow.exactWeight
  cases h : row.seen with
  | exact x => simp only [hg x h, exactTerm]; ring
  | range p q => simp

/-- **The coordinates.** At `s > 0` and `b > 0` the point `(s, a, b)` is the Weibull with the offset `m - u / s`, the shape `b / s` and the scale `u e^(-s a / b) / s`. The density is for the
unit `u`, so the log-likelihood has `log u` more for each exact failure. -/
theorem chart_is_weibull {rows : ι → WindowRow} {m u s a b : ℝ} (hu : 0 < u) (hs : 0 < s) (hb : 0 < b) (hg : Before rows (m - u / s)) :
    chartWindow rows m u s a b = weibullWindow rows (m - u / s) (u * farScale s a b) (b / s) + exactCount rows * log u := by
  unfold chartWindow weibullWindow windowLogLik exactCount
  rw [Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => WindowRow.term_congr (fun t => chartCum_is hu hs hb t) fun x hx => chartHaz_is hu hs hb ?_
  have := hg i
  rw [WindowRow.known, hx] at this
  exact (ahead_iff hu hs).mpr (WithTop.coe_lt_coe.mp this)

/-- **Each Weibull is a point.** With `s = u / (m - gamma)`, `b = s beta` and `a = beta log ((m - gamma) / alpha)`, as on the page. -/
theorem weibull_is_chart {rows : ι → WindowRow} {m u gamma alpha beta : ℝ} (hu : 0 < u) (hm : gamma < m) (ha : 0 < alpha) (hb : 0 < beta) (hg : Before rows gamma) :
    chartWindow rows m u (u / (m - gamma)) (beta * log ((m - gamma) / alpha)) (u / (m - gamma) * beta) =
      weibullWindow rows gamma alpha beta + exactCount rows * log u := by
  have hw : 0 < m - gamma := by linarith
  have hs : 0 < u / (m - gamma) := by positivity
  have e1 : m - u / (u / (m - gamma)) = gamma := by field_simp; ring
  have e2 : u / (m - gamma) * beta / (u / (m - gamma)) = beta := by field_simp
  have e3 : u * farScale (u / (m - gamma)) (beta * log ((m - gamma) / alpha)) (u / (m - gamma) * beta) = alpha := by
    have : u / (m - gamma) * (beta * log ((m - gamma) / alpha)) / (u / (m - gamma) * beta) = log ((m - gamma) / alpha) := by field_simp
    rw [farScale, this, exp_neg, exp_log (by positivity)]
    field_simp
  have := chart_is_weibull (rows := rows) (a := beta * log ((m - gamma) / alpha)) hu hs (mul_pos hs hb) (by rwa [e1])
  rwa [e1, e2, e3] at this

/-! ## The package's log-likelihood -/

/-- A row of the package (`x`, `c`, `n`, `tl`, `tr`) as the page writes it: a unit still running at `x` failed after `x` and by the end of its window, and one found failed at `x` failed after
the start of its window and by `x`. -/
def packageRow (row : OffsetRow) : WindowRow where
  l := row.l
  seen := match row.seen with
    | .failedAt x => .exact x
    | .running x => .range x row.r
    | .failedBy x => .range row.l x
    | .failedBetween a b => .range a b
  r := row.r
  n := row.n

omit [Fintype ι] in
lemma packageRow_legal {row : OffsetRow} (h : row.Legal) : (packageRow row).Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  refine ⟨h.1, ?_⟩
  cases seen with
  | failedAt x => exact h.2
  | running x =>
    refine ⟨h.2.1, fun a b ha hb => ?_, le_rfl⟩
    have h2 : (x : WithTop ℝ) < r := h.2.2
    obtain rfl : r = b := hb
    obtain rfl : x = a := WithBot.coe_injective ha
    exact WithTop.coe_lt_coe.mp h2
  | failedBy x =>
    refine ⟨le_rfl, fun a b ha hb => ?_, h.2.2⟩
    have h2 : l < x := h.2.1
    obtain rfl : l = a := ha
    obtain rfl : x = b := WithTop.coe_injective hb
    exact WithBot.coe_lt_coe.mp h2
  | failedBetween a b =>
    refine ⟨h.2.1, fun a' b' ha hb => ?_, h.2.2.2⟩
    obtain rfl : a = a' := WithBot.coe_injective ha
    obtain rfl : b = b' := WithTop.coe_injective hb
    exact h.2.2.1

omit [Fintype ι] in
lemma packageRow_known (row : OffsetRow) : (packageRow row).known = row.knownBy := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> rfl

omit [Fintype ι] in
lemma packageRow_logLik {row : OffsetRow} (h : row.Legal) {gamma alpha beta : ℝ} (hg : row.After gamma) (ha : 0 < alpha) (hb : 0 < beta) :
    row.logLik (offsetWeibull gamma alpha beta) = (packageRow row).n * (packageRow row).term (fun t => hazAt t gamma alpha beta) (offsetCum gamma alpha beta) := by
  have hl := packageRow_legal h
  have hk : (gamma : WithTop ℝ) < (packageRow row).known := by rw [packageRow_known]; exact hg
  have R := weibull_rises (gamma := gamma) ha hb
  have hs : ∀ t, (offsetWeibull gamma alpha beta).sf t = exp (-offsetCum gamma alpha beta t) := fun t => by rw [sf_less hb]; rfl
  have hpast : ∀ l : WithBot ℝ, (offsetWeibull gamma alpha beta).past l = exp (-atStart (offsetCum gamma alpha beta) l) := fun l => by
    induction l with
    | bot => simp [Lifetime.past]
    | coe l => simp [Lifetime.past, hs]
  have hend : ∀ r : WithTop ℝ, (offsetWeibull gamma alpha beta).beyond r = fade (r.map (offsetCum gamma alpha beta)) := fun r => by
    induction r with
    | top => simp [Lifetime.beyond]
    | coe r => simp [Lifetime.beyond, hs]
  have hrange : ∀ p q, (packageRow row).seen = .range p q → row.seenChance (offsetWeibull gamma alpha beta) =
      exp (-atStart (offsetCum gamma alpha beta) p) - fade (q.map (offsetCum gamma alpha beta)) →
      row.logLik (offsetWeibull gamma alpha beta) = (packageRow row).n * (packageRow row).term (fun t => hazAt t gamma alpha beta) (offsetCum gamma alpha beta) := by
    intro p q e e2
    obtain ⟨h1, -, h3⟩ := range_is_chance R hl e hk (fun t => hazAt t gamma alpha beta)
    have hw : row.windowChance (offsetWeibull gamma alpha beta) = exp (-atStart (offsetCum gamma alpha beta) (packageRow row).l) - fade ((packageRow row).r.map (offsetCum gamma alpha beta)) := by
      rw [OffsetRow.windowChance, hpast, hend]; rfl
    have hwpos := OffsetRow.windowChance_pos h hg ha hb
    have hspos := OffsetRow.seenChance_pos h hg ha hb
    rw [h3, OffsetRow.logLik, ← e2, ← hw, log_div hspos.ne' hwpos.ne']
    rfl
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x =>
    have hx : gamma < x := WithTop.coe_lt_coe.mp hg
    have hp : 0 < (x - gamma) / alpha := div_pos (by linarith) ha
    have hw := exact_hazard_pos R hl (x := x) rfl hk
    have e1 : OffsetRow.seenChance (offsetWeibull gamma alpha beta) ⟨.failedAt x, l, r, n⟩ = exp (hazAt x gamma alpha beta) * exp (-offsetCum gamma alpha beta x) := by
      simp only [OffsetRow.seenChance, offsetWeibull, not_le.mpr hx, ite_false, dens, hazAt, offsetCum]
      rw [exp_log (by positivity), max_eq_left (by linarith)]
    have e2 : OffsetRow.windowChance (offsetWeibull gamma alpha beta) ⟨.failedAt x, l, r, n⟩ =
        exp (-atStart (offsetCum gamma alpha beta) l) - fade (r.map (offsetCum gamma alpha beta)) := by rw [OffsetRow.windowChance, hpast, hend]
    have e3 : 1 - exp (atStart (offsetCum gamma alpha beta) l) * fade (r.map (offsetCum gamma alpha beta)) =
        exp (atStart (offsetCum gamma alpha beta) l) * (exp (-atStart (offsetCum gamma alpha beta) l) - fade (r.map (offsetCum gamma alpha beta))) := by
      rw [mul_sub, ← exp_add]; simp
    rw [OffsetRow.logLik, e1, e2, log_mul (exp_ne_zero _) (exp_ne_zero _), log_exp, log_exp]
    change _ = n * (hazAt x gamma alpha beta - (offsetCum gamma alpha beta x - atStart (offsetCum gamma alpha beta) l) -
      logWithin (atStart (offsetCum gamma alpha beta) l) (r.map (offsetCum gamma alpha beta)))
    change 0 < exp (-atStart (offsetCum gamma alpha beta) l) - fade (r.map (offsetCum gamma alpha beta)) at hw
    rw [logWithin_eq, e3, log_mul (exp_ne_zero _) hw.ne', log_exp]
    change n * _ = n * _
    ring
  | running x => exact hrange x r rfl (by simp [OffsetRow.seenChance, hs, hend])
  | failedBy x => exact hrange l x rfl (by simp [OffsetRow.seenChance, hs, hpast])
  | failedBetween a b => exact hrange a b rfl (by simp [OffsetRow.seenChance, hs])

/-- **The package's log-likelihood is that of the page's rows**, for an offset before every age by which a unit is known to have failed. -/
theorem package_rows {rows : List OffsetRow} (h : ∀ row ∈ rows, row.Legal) {gamma alpha beta : ℝ} (hg : ∀ row ∈ rows, row.After gamma) (ha : 0 < alpha) (hb : 0 < beta) :
    offsetLogLik rows gamma alpha beta = weibullWindow (fun i : Fin rows.length => packageRow rows[i]) gamma alpha beta := by
  unfold offsetLogLik lawLogLik weibullWindow windowLogLik
  rw [← Fin.sum_univ_fun_getElem]
  exact Finset.sum_congr rfl fun i _ => packageRow_logLik (h _ (List.getElem_mem i.2)) (hg _ (List.getElem_mem i.2)) ha hb

end Surpyval.OffsetWindow
