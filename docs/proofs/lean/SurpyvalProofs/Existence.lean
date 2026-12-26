import SurpyvalProofs.NoWindows
import SurpyvalProofs.LateEntry

/-!
# When there is a best answer, without truncation

The data have no windows, as in `NoWindows.lean`.

* If some failure has a known age, or some range starts after the age `0`, there is a best answer exactly if no one age
  explains every row (`best_iff_no_windows`).
* If every unit was only found failed or still running, there is a single best answer exactly if no one age explains
  every row and the mean log age of the units found failed is above that of the units still running
  (`best_iff_only_censored`).

These are Theorems 2 and 3 of the page "Proofs That a Fit Has a Solution" for the Weibull. That there is no
second peak is in `NoWindows.lean`.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The data and the two means -/

/-- A failure at a known age, or a range that starts after the age `0`. -/
def Row.TwoEnds (row : Row) : Prop :=
  (∃ x, row.seen = .failedAt x) ∨ ∃ a b, row.seen = .failedBetween a b ∧ 0 < a

/-- The unit was only found failed at some age, or was still running. (A range from the age `0` says the same as
"found failed at its end".) -/
def Row.OnlyCensored (row : Row) : Prop :=
  match row.seen with
  | .failedAt _ => False
  | .running _ => True
  | .failedBy _ => True
  | .failedBetween a _ => a = 0

/-- The weight of the units found failed. -/
def Row.found (row : Row) : ℝ :=
  match row.seen with
  | .failedBy _ => row.n
  | .failedBetween _ _ => row.n
  | _ => 0

/-- The weight of the units still running; one "running at the age 0" says nothing and does not count. -/
noncomputable def Row.alive (row : Row) : ℝ :=
  match row.seen with
  | .running x => if 0 < x then row.n else 0
  | _ => 0

/-- The mean log age at which the units found failed were found. -/
noncomputable def meanLogFound (rows : List Row) : ℝ :=
  (rows.map fun row => row.found * log row.last).sum / (rows.map Row.found).sum

/-- The mean log age of the units still running. -/
noncomputable def meanLogAlive (rows : List Row) : ℝ :=
  (rows.map fun row => row.alive * log row.last).sum / (rows.map Row.alive).sum

/-! ## The log-likelihood in `b = beta` and `c = -beta * log alpha`, for `b = 0` as well -/

noncomputable def logF (z : ℝ) : ℝ := log (1 - exp (-exp z))

/-- what a row without a window adds -/
noncomputable def val (row : Row) (b c : ℝ) : ℝ :=
  row.n * match row.seen with
    | .failedAt x => log b + (b * log x + c) - log x + -exp (b * log x + c)
    | .running x => if 0 < x then -exp (b * log x + c) else 0
    | .failedBy x => logF (b * log x + c)
    | .failedBetween p q => if 0 < p then
        log (exp (-exp (b * log p + c)) - exp (-exp (b * log q + c))) else logF (b * log q + c)

noncomputable def vals (rows : List Row) (b c : ℝ) : ℝ := (rows.map fun row => val row b c).sum

lemma lineRow_eq_val {row : Row} (h : row.Legal) (hw : row.NoWindow) {b : ℝ} (hb : 0 < b) (c : ℝ) :
    lineRow row (b, c) = val row b c := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  obtain ⟨hn, -, h⟩ := h
  simp only [lineRow, Row.logLik, Row.windowChance, val]
  rw [window_from_zero hb, log_one, sub_zero]
  congr 1
  cases seen with
  | failedAt x =>
    have hx : 0 < x := h.1
    simp only [Row.seenChance]; rw [log_dens_line hb hx]
  | running x =>
    have hx : 0 ≤ x := h.1
    simp only [Row.seenChance, between]
    split_ifs with h0
    · rw [surv_line hb h0, log_exp]
    · rw [le_antisymm (not_lt.mp h0) hx, surv_zero hb, log_one]
  | failedBy x =>
    have hx : 0 < x := h.1
    simp only [Row.seenChance, between, logF]
    rw [surv_zero hb, surv_line hb hx]
  | failedBetween p q =>
    have hp : 0 ≤ p := h.1
    have hq : 0 < q := lt_of_le_of_lt hp h.2.1
    simp only [Row.seenChance, between, logF]
    split_ifs with h0
    · rw [surv_line hb h0, surv_line hb hq]
    · rw [le_antisymm (not_lt.mp h0) hp, surv_zero hb, surv_line hb hq]

lemma logLik_eq_vals {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) {b : ℝ} (hb : 0 < b) (c : ℝ) :
    logLik rows (exp (-c / b)) b = vals rows b c := by
  unfold logLik vals
  congr 1
  exact List.map_congr_left fun row hrow => lineRow_eq_val (h row hrow) (hw row hrow) hb c

/-- A best answer is a highest point in `(b, c)`. -/
lemma best_iff_vals {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    IsBest rows a b ↔ ∀ b' c', 0 < b' → vals rows b' c' ≤ vals rows b (-(b * log a)) := by
  have e : ∀ a b, 0 < a → 0 < b → logLik rows a b = vals rows b (-(b * log a)) := by
    intro a b ha hb
    rw [← logLik_eq_vals h hw hb, line_of_scale ha hb]
  constructor
  · rintro ⟨-, -, hbest⟩ b' c' hb'
    rw [← e a b ha hb, ← logLik_eq_vals h hw hb']
    exact hbest _ _ (exp_pos _) hb'
  · intro hmax
    refine ⟨ha, hb, fun a' b' ha' hb' => ?_⟩
    rw [e a b ha hb, e a' b' ha' hb']
    exact hmax _ _ hb'

lemma best_of_vals {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) {b c : ℝ} (hb : 0 < b)
    (hmax : ∀ b' c', 0 < b' → vals rows b' c' ≤ vals rows b c) :
    IsBest rows (exp (-c / b)) b := by
  refine (best_iff_vals h hw (exp_pos _) hb).mpr ?_
  rw [log_exp, show -(b * (-c / b)) = c by field_simp]
  exact hmax

/-! ## If one age explains every row -/

lemma one_sub_pos (z : ℝ) : 0 < 1 - exp (-exp z) := by
  have : exp (-exp z) < 1 := by rw [exp_lt_one_iff]; linarith [exp_pos z]
  linarith

lemma logF_mono {y z : ℝ} (h : y ≤ z) : logF y ≤ logF z := by
  unfold logF
  apply log_le_log (one_sub_pos y)
  have := exp_le_exp.mpr (neg_le_neg (exp_le_exp.mpr h))
  linarith

/-- Gathering the law at the age that explains every row loses nothing. -/
lemma gather {row : Row} (h : row.Legal) (hw : row.NoWindow) {t : ℝ} (ht : 0 < t)
    (he : row.ExplainedBy t) {b c s : ℝ} (hb : 0 < b) (hs : 0 < s) :
    val row b c ≤ val row (b + s) (c - s * log t) ∧
      (row.TwoEnds → val row b c < val row (b + s) (c - s * log t)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  obtain ⟨hn, -, h⟩ := h
  have move : ∀ x, (b + s) * log x + (c - s * log t) = b * log x + c + s * (log x - log t) :=
    fun x => by ring
  have up : ∀ {x}, 0 < x → t ≤ x → b * log x + c ≤ (b + s) * log x + (c - s * log t) := by
    intro x _ htx
    rw [move]; nlinarith [mul_nonneg hs.le (sub_nonneg.mpr (log_le_log ht htx))]
  have down : ∀ {x}, 0 < x → x ≤ t → (b + s) * log x + (c - s * log t) ≤ b * log x + c := by
    intro x hx hxt
    rw [move]; nlinarith [mul_nonneg hs.le (sub_nonneg.mpr (log_le_log hx hxt))]
  simp only [val]
  cases seen with
  | failedAt x =>
    have hx : 0 < x := h.1
    have e : x = t := le_antisymm he.1 (he.2 (WithTop.coe_lt_top x))
    subst e
    have k : n * (log b + (b * log x + c) - log x + -exp (b * log x + c)) <
        n * (log (b + s) + ((b + s) * log x + (c - s * log x)) - log x +
          -exp ((b + s) * log x + (c - s * log x))) := by
      rw [show (b + s) * log x + (c - s * log x) = b * log x + c by ring]
      have := log_lt_log hb (show b < b + s by linarith)
      apply mul_lt_mul_of_pos_left _ hn
      linarith
    exact ⟨k.le, fun _ => k⟩
  | running x =>
    refine ⟨mul_le_mul_of_nonneg_left ?_ hn.le, ?_⟩
    · simp only
      split_ifs with h0
      · exact neg_le_neg (exp_le_exp.mpr (down h0 (he h0)))
      · exact le_rfl
    · rintro (⟨y, hy⟩ | ⟨p, q, hy, -⟩) <;> simp at hy
  | failedBy x =>
    refine ⟨mul_le_mul_of_nonneg_left ?_ hn.le, ?_⟩
    · exact logF_mono (up h.1 (he (WithTop.coe_lt_top x)))
    · rintro (⟨y, hy⟩ | ⟨p, q, hy, -⟩) <;> simp at hy
  | failedBetween p q =>
    have hp : 0 ≤ p := h.1
    have hpq : p < q := h.2.1
    have hq : 0 < q := lt_of_le_of_lt hp hpq
    have htq : t ≤ q := he.2 (WithTop.coe_lt_top q)
    simp only
    split_ifs with h0
    · have hpt : p ≤ t := he.1 h0
      have k : n * log (exp (-exp (b * log p + c)) - exp (-exp (b * log q + c))) <
          n * log (exp (-exp ((b + s) * log p + (c - s * log t))) -
            exp (-exp ((b + s) * log q + (c - s * log t)))) := by
        apply mul_lt_mul_of_pos_left _ hn
        have hl := log_lt_log h0 hpq
        have hz : b * log p + c < b * log q + c := by gcongr
        apply log_lt_log (sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr hz))))
        have d1 := down h0 hpt
        have d2 := up hq htq
        have m1 := exp_le_exp.mpr (neg_le_neg (exp_le_exp.mpr d1))
        have m2 := exp_le_exp.mpr (neg_le_neg (exp_le_exp.mpr d2))
        rcases hpt.eq_or_lt with h1 | h1
        · have h2 : t < q := h1 ▸ hpq
          have h3 : b * log q + c < (b + s) * log q + (c - s * log t) := by
            rw [move]; nlinarith [mul_pos hs (sub_pos.mpr (log_lt_log ht h2))]
          linarith [exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr h3))]
        · have h3 : (b + s) * log p + (c - s * log t) < b * log p + c := by
            rw [move]; nlinarith [mul_pos hs (sub_pos.mpr (log_lt_log h0 h1))]
          linarith [exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr h3))]
      exact ⟨k.le, fun _ => k⟩
    · refine ⟨mul_le_mul_of_nonneg_left (logF_mono (up hq htq)) hn.le, ?_⟩
      rintro (⟨y, hy⟩ | ⟨p', q', hy, hp'⟩)
      · simp at hy
      · simp only [Seen.failedBetween.injEq] at hy
        rw [hy.1] at h0; exact absurd hp' h0

lemma gather_all {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) {t : ℝ} (ht : 0 < t) (he : ∀ row ∈ rows, row.ExplainedBy t)
    {b c s : ℝ} (hb : 0 < b) (hs : 0 < s) :
    vals rows b c ≤ vals rows (b + s) (c - s * log t) ∧
      ((∃ row ∈ rows, row.TwoEnds) → vals rows b c < vals rows (b + s) (c - s * log t)) := by
  have k := sum_mean (rows := rows) (f := fun row => val row b c)
    (g := fun row => val row (b + s) (c - s * log t))
    fun row hrow => (gather (h row hrow) (hw row hrow) ht (he row hrow) hb hs).1
  exact ⟨k.1, fun ⟨row, hrow, h2⟩ => k.2 ⟨row, hrow,
    (gather (h row hrow) (hw row hrow) ht (he row hrow) hb hs).2 h2⟩⟩

/-! ## If none does: two rows that no one age explains -/

/-- The unit lived at least to the age `s`. -/
def Row.LivedTo (s : ℝ) (row : Row) : Prop :=
  0 < s ∧ match row.seen with
    | .failedAt x => x = s
    | .running x => x = s
    | .failedBy _ => False
    | .failedBetween a _ => a = s

/-- The unit failed by the age `e`. -/
def Row.DeadBy (e : ℝ) (row : Row) : Prop :=
  0 < e ∧ match row.seen with
    | .failedAt x => x = e
    | .running _ => False
    | .failedBy x => x = e
    | .failedBetween _ b => b = e

lemma explained_of {row : Row} (h : row.Legal) (hw : row.NoWindow) {t : ℝ}
    (h1 : ∀ s, row.LivedTo s → s ≤ t) (h2 : ∀ e, row.DeadBy e → t ≤ e) : row.ExplainedBy t := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  obtain ⟨hn, -, h⟩ := h
  cases seen with
  | failedAt x => exact ⟨h1 x ⟨h.1, rfl⟩, fun _ => h2 x ⟨h.1, rfl⟩⟩
  | running x => exact fun hx => h1 x ⟨hx, rfl⟩
  | failedBy x => exact fun _ => h2 x ⟨h.1, rfl⟩
  | failedBetween a b =>
    exact ⟨fun ha => h1 a ⟨ha, rfl⟩, fun _ => h2 b ⟨lt_of_le_of_lt h.1 h.2.1, rfl⟩⟩

lemma ends_finite (rows : List Row) (P : ℝ → Row → Prop) (hP : ∀ row s s', P s row → P s' row → s = s') :
    {s : ℝ | ∃ row ∈ rows, P s row}.Finite := by
  induction rows with
  | nil => simp
  | cons row rows ih =>
    have : {s : ℝ | ∃ r ∈ row :: rows, P s r} ⊆ {s | P s row} ∪ {s | ∃ r ∈ rows, P s r} := by
      rintro s ⟨r, hr, hs⟩
      rcases List.mem_cons.mp hr with rfl | hr
      · exact Or.inl hs
      · exact Or.inr ⟨r, hr, hs⟩
    exact ((Set.Subsingleton.finite fun s hs s' hs' => hP row s s' hs hs').union ih).subset this

/-- If no one age explains every row, one unit lived to an age by which another had failed before. -/
lemma two_rows {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hw : ∀ row ∈ rows, row.NoWindow)
    (hn : ¬OneAgeExplains rows) :
    ∃ s e, e < s ∧ (∃ row ∈ rows, row.LivedTo s) ∧ ∃ row ∈ rows, row.DeadBy e := by
  by_contra hc
  push Not at hc
  apply hn
  have fin1 := ends_finite rows (fun s row => row.LivedTo s) (by
    rintro ⟨seen, l, r, n⟩ s s' ⟨-, h1⟩ ⟨-, h2⟩
    cases seen <;> simp only at h1 h2 <;> linarith)
  by_cases hne : {s : ℝ | ∃ row ∈ rows, row.LivedTo s}.Nonempty
  · obtain ⟨t, ⟨row, hrow, ht⟩, hmax⟩ := Set.exists_max_image _ id fin1 hne
    refine ⟨t, ht.1, fun row' hrow' => explained_of (h row' hrow') (hw row' hrow')
      (fun s hs => hmax s ⟨row', hrow', hs⟩) fun e he => ?_⟩
    by_contra hlt
    exact hc t e (not_le.mp hlt) ⟨row, hrow, ht⟩ row' hrow' he
  · have no : ∀ row ∈ rows, ∀ s, ¬row.LivedTo s := fun row hrow s hs => hne ⟨s, row, hrow, hs⟩
    have fin2 := ends_finite rows (fun s row => row.DeadBy s) (by
      rintro ⟨seen, l, r, n⟩ s s' ⟨-, h1⟩ ⟨-, h2⟩
      cases seen <;> simp only at h1 h2 <;> linarith)
    by_cases hne2 : {s : ℝ | ∃ row ∈ rows, row.DeadBy s}.Nonempty
    · obtain ⟨t, ⟨row, hrow, ht⟩, hmin⟩ := Set.exists_min_image _ id fin2 hne2
      exact ⟨t, ht.1, fun row' hrow' => explained_of (h row' hrow') (hw row' hrow')
        (fun s hs => absurd hs (no row' hrow' s)) fun e he => hmin e ⟨row', hrow', he⟩⟩
    · exact ⟨1, one_pos, fun row' hrow' => explained_of (h row' hrow') (hw row' hrow')
        (fun s hs => absurd hs (no row' hrow' s))
        fun e he => absurd ⟨e, row', hrow', he⟩ hne2⟩

/-! ## Bounds from above -/

/-- where the bounds hold: a shape above 0, or 0 if all rows are only censored -/
def Fine (row : Row) (b : ℝ) : Prop := 0 < b ∨ (b = 0 ∧ row.OnlyCensored)

lemma logF_le (z : ℝ) : logF z ≤ z := by
  unfold logF
  calc log (1 - exp (-exp z)) ≤ log (exp z) := by
        apply log_le_log (one_sub_pos z)
        linarith [add_one_le_exp (-exp z)]
    _ = z := log_exp z

lemma logF_nonpos (z : ℝ) : logF z ≤ 0 :=
  log_nonpos (one_sub_pos z).le (by linarith [exp_pos (-exp z)])

/-- the part of the bound that does not depend on `c` -/
noncomputable def base (row : Row) (b : ℝ) : ℝ := row.failed * log b + row.failed * -log row.last

lemma half_exp (z : ℝ) : z ≤ exp z / 2 := by
  have h1 := add_one_le_exp (z - log 2)
  rw [exp_sub, exp_log two_pos] at h1
  linarith [log_two_lt_d9]

lemma range_bounds {p q b c : ℝ} (hp : 0 < p) (hpq : p < q) (hb : 0 < b) :
    0 < exp (-exp (b * log p + c)) - exp (-exp (b * log q + c)) ∧
    log (exp (-exp (b * log p + c)) - exp (-exp (b * log q + c))) ≤ -exp (b * log p + c) ∧
    log (exp (-exp (b * log p + c)) - exp (-exp (b * log q + c))) ≤ logF (b * log q + c) := by
  have hz : b * log p + c < b * log q + c := by
    have := log_lt_log hp hpq
    gcongr
  have h0 : 0 < exp (-exp (b * log p + c)) - exp (-exp (b * log q + c)) :=
    sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr hz)))
  refine ⟨h0, ?_, ?_⟩
  · calc _ ≤ log (exp (-exp (b * log p + c))) :=
          log_le_log h0 (by linarith [exp_pos (-exp (b * log q + c))])
      _ = _ := log_exp _
  · apply log_le_log h0
    have : exp (-exp (b * log p + c)) < 1 := by
      rw [exp_lt_one_iff]; linarith [exp_pos (b * log p + c)]
    linarith

lemma val_bounds {row : Row} (h : row.Legal) (hw : row.NoWindow) {b : ℝ} (hb : Fine row b) (c : ℝ) :
    val row b c ≤ base row b ∧
    (∀ s, row.LivedTo s → val row b c ≤ base row b + -(row.n / 2 * exp (b * log s + c))) ∧
    (∀ e, row.DeadBy e → val row b c ≤ base row b + row.n * (b * log e + c)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  obtain ⟨hn, -, h⟩ := h
  have hn : 0 < n := hn
  simp only [val, base, Row.failed, Row.last, Row.LivedTo, Row.DeadBy]
  cases seen with
  | failedAt x =>
    simp only
    set z := b * log x + c with hz
    have h1 := half_exp z
    have h0 := exp_pos z
    refine ⟨by nlinarith, ?_, ?_⟩
    · rintro s ⟨-, rfl⟩; rw [← hz]; nlinarith
    · rintro e ⟨-, rfl⟩; rw [← hz]; nlinarith
  | running x =>
    simp only [zero_mul, add_zero, zero_add]
    refine ⟨?_, ?_, fun e he => absurd he.2 id⟩
    · split_ifs
      · nlinarith [exp_pos (b * log x + c)]
      · simp
    · rintro s ⟨hs, rfl⟩
      rw [ite_eq_left hs]; nlinarith [exp_pos (b * log x + c)]
  | failedBy x =>
    simp only [zero_mul, add_zero, zero_add]
    refine ⟨mul_nonpos_of_nonneg_of_nonpos hn.le (logF_nonpos _), fun s hs => absurd hs.2 id, ?_⟩
    rintro e ⟨-, rfl⟩
    exact mul_le_mul_of_nonneg_left (logF_le _) hn.le
  | failedBetween p q =>
    have hpq : p < q := h.2.1
    simp only [zero_mul, add_zero, zero_add]
    by_cases h0 : 0 < p
    · have hb : 0 < b := by
        rcases hb with hb | ⟨-, hb⟩
        · exact hb
        · exact absurd hb h0.ne'
      obtain ⟨-, k1, k2⟩ := range_bounds (c := c) h0 hpq hb
      rw [ite_eq_left h0]
      have e0 := exp_pos (b * log p + c)
      refine ⟨mul_nonpos_of_nonneg_of_nonpos hn.le (by linarith), ?_, ?_⟩
      · rintro s ⟨-, rfl⟩; nlinarith [mul_le_mul_of_nonneg_left k1 hn.le]
      · rintro e ⟨-, rfl⟩
        exact mul_le_mul_of_nonneg_left (k2.trans (logF_le _)) hn.le
    · rw [ite_eq_right h0]
      refine ⟨mul_nonpos_of_nonneg_of_nonpos hn.le (logF_nonpos _), ?_, ?_⟩
      · rintro s ⟨hs, rfl⟩; exact absurd hs h0
      · rintro e ⟨-, rfl⟩
        exact mul_le_mul_of_nonneg_left (logF_le _) hn.le

lemma sum_le_one {rows : List Row} {f g : Row → ℝ} (h : ∀ row ∈ rows, f row ≤ g row) {row : Row}
    (hrow : row ∈ rows) {A : ℝ} (hA : f row ≤ g row + A) :
    (rows.map f).sum ≤ (rows.map g).sum + A := by
  induction rows with
  | nil => exact absurd hrow List.not_mem_nil
  | cons r rows ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hrow with rfl | h'
    · have := List.sum_le_sum fun row hrow => h row (List.mem_cons_of_mem _ hrow)
      linarith
    · have := ih (fun row hrow => h row (List.mem_cons_of_mem _ hrow)) h'
      linarith [h r List.mem_cons_self]

lemma base_sum (rows : List Row) (b : ℝ) : (rows.map fun row => base row b).sum =
    failedWeight rows * log b + (rows.map fun row => row.failed * -log row.last).sum := by
  unfold failedWeight base
  rw [List.sum_map_add, List.sum_map_mul_right]

lemma linear_exp_le {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (w : ℝ) :
    p * w - q * exp w ≤ p * log (p / q) := by
  have k := log_le_sub_one_of_pos (x := q * exp w / p) (by positivity)
  rw [log_div (by positivity) hp.ne', log_mul hq.ne' (exp_ne_zero _), log_exp] at k
  rw [log_div hp.ne' hq.ne']
  have k2 := mul_le_mul_of_nonneg_left k hp.le
  have e : p * (q * exp w / p - 1) = q * exp w - p := by field_simp
  rw [e] at k2; linarith

lemma log_le_line {N d : ℝ} (hN : 0 ≤ N) (hd : 0 < d) : ∃ C, 0 ≤ C ∧ ∀ b, 0 ≤ b → N * log b ≤ d * b + C := by
  refine ⟨|N * log ((N + 1) / d)|, abs_nonneg _, fun b hb => ?_⟩
  have h2 := le_abs_self (N * log ((N + 1) / d))
  rcases hb.eq_or_lt with h | h
  · rw [← h, log_zero, mul_zero, mul_zero, zero_add]; exact abs_nonneg _
  · have k := log_le_sub_one_of_pos (x := d * b / (N + 1)) (by positivity)
    rw [log_div (by positivity) (by positivity), log_mul hd.ne' h.ne'] at k
    rw [log_div (by positivity) hd.ne'] at h2 ⊢
    have k2 := mul_le_mul_of_nonneg_left k hN
    have e : N * (d * b / (N + 1) - 1) ≤ d * b := by
      have : N * (d * b / (N + 1)) ≤ d * b := by
        rw [mul_div_assoc', div_le_iff₀ (by positivity)]
        nlinarith [mul_pos hd h]
      linarith
    linarith

/-- **The key.** If no one age explains every row, the points above any level have a bounded shape and a bounded
place. -/
lemma bounded_above {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) (hn : ¬OneAgeExplains rows) :
    (∃ C, ∀ b c, (∀ row ∈ rows, Fine row b) → 0 ≤ b →
      vals rows b c ≤ failedWeight rows * log b + C) ∧
    ∀ K, ∃ B R, ∀ b c, (∀ row ∈ rows, Fine row b) → 0 ≤ b → K ≤ vals rows b c → b ≤ B ∧ |c| ≤ R := by
  obtain ⟨s, e, hes, ⟨r1, hr1, hs⟩, r2, hr2, he⟩ := two_rows h hw hn
  have hd : 0 < log s - log e := sub_pos.mpr (log_lt_log he.1 hes)
  set d := log s - log e with hd'
  set N := failedWeight rows with hN'
  set C := (rows.map fun row => row.failed * -log row.last).sum with hC
  set q := r1.n / 4 with hq'
  set p := r2.n / 2 with hp'
  have hq : 0 < q := by have := (h r1 hr1).1; positivity
  have hp : 0 < p := by have := (h r2 hr2).1; positivity
  have hN : 0 ≤ N := by
    apply List.sum_nonneg
    intro y hy
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
    unfold Row.failed; split
    · exact (h row hrow).1.le
    · exact le_rfl
  -- the mean of the bounds from the two rows
  have main : ∀ b c, (∀ row ∈ rows, Fine row b) → vals rows b c ≤
      N * log b + C + (p * (b * log e + c) - q * exp (b * log e + c + b * d)) := by
    intro b c hf
    have all := fun row hrow => (val_bounds (h row hrow) (hw row hrow) (hf row hrow) c).1
    have b1 := sum_le_one all hr1 ((val_bounds (h r1 hr1) (hw r1 hr1) (hf r1 hr1) c).2.1 s hs)
    have b2 := sum_le_one all hr2 ((val_bounds (h r2 hr2) (hw r2 hr2) (hf r2 hr2) c).2.2 e he)
    rw [base_sum] at b1 b2
    have e1 : b * log e + c + b * d = b * log s + c := by rw [hd']; ring
    rw [e1]
    unfold vals
    rw [hq', hp']
    linarith
  set M := p * log (p / q) with hM
  have main2 : ∀ b c, (∀ row ∈ rows, Fine row b) → vals rows b c ≤ N * log b + C + M - p * d * b := by
    intro b c hf
    have h1 := main b c hf
    have h2 := linear_exp_le hp hq (b * log e + c + b * d)
    linarith
  refine ⟨⟨C + M, fun b c hf hb => ?_⟩, fun K => ?_⟩
  · have h1 := main2 b c hf
    have : 0 ≤ p * d * b := by positivity
    linarith
  · have hpd : 0 < p * d / 2 := by positivity
    obtain ⟨L, hL, hlog⟩ := log_le_line hN hpd
    set B := (L + C + M - K) / (p * d / 2) with hB
    set M' := p * d / 2 * |B| + L + C - K with hM'
    set M2 := p * log (p / (q / 2)) with hM2
    set U := |M' / p| + |(M' + M2) / (q / 2)| with hU
    refine ⟨B, U + |B| * |log e|, fun b c hf hb hK => ?_⟩
    have hbB : b ≤ B := by
      have h1 := main2 b c hf
      have h2 := hlog b hb
      rw [hB, le_div_iff₀ hpd]; linarith
    refine ⟨hbB, ?_⟩
    have hbB' : b ≤ |B| := hbB.trans (le_abs_self B)
    set u := b * log e + c with hu
    have h1 : -M' ≤ p * u - q * exp (u + b * d) := by
      have h1 := main b c hf
      have h2 := hlog b hb
      have h3 : p * d / 2 * b ≤ p * d / 2 * |B| := by gcongr
      linarith
    have h2 : exp u ≤ exp (u + b * d) := exp_le_exp.mpr (by nlinarith [mul_nonneg hb hd.le])
    have h3 : -M' ≤ p * u - q * exp u := by nlinarith
    have low : -(M' / p) ≤ u := by
      rw [← neg_div, div_le_iff₀ hp]; nlinarith [mul_pos hq (exp_pos u)]
    have high : u ≤ (M' + M2) / (q / 2) := by
      have h4 := linear_exp_le hp (show 0 < q / 2 by positivity) u
      have h5 : u ≤ exp u := by linarith [add_one_le_exp u]
      rw [le_div_iff₀ (by positivity)]
      nlinarith
    have hu' : |u| ≤ U := by
      rw [abs_le]
      constructor
      · linarith [le_abs_self (M' / p), abs_nonneg ((M' + M2) / (q / 2))]
      · linarith [le_abs_self ((M' + M2) / (q / 2)), abs_nonneg (M' / p)]
    have e2 : c = u - b * log e := by rw [hu]; ring
    calc |c| ≤ |u| + |b * log e| := by rw [e2]; exact abs_sub u _
      _ ≤ U + |B| * |log e| := by
        rw [abs_mul, abs_of_nonneg hb]; gcongr

/-- If no one age explains every row there are two different ends. -/
lemma twoAges_of {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hw : ∀ row ∈ rows, row.NoWindow)
    (hn : ¬OneAgeExplains rows) : TwoAges rows := by
  obtain ⟨s, e, hes, ⟨r1, hr1, hs0, hs⟩, r2, hr2, he0, he⟩ := two_rows h hw hn
  refine Or.inr ⟨s, e, hes.ne', ⟨r1, hr1, hs0, ?_⟩, r2, hr2, he0, ?_⟩
  · cases hk : r1.seen <;> simp only [hk] at hs ⊢ <;> simp_all
  · cases hk : r2.seen <;> simp only [hk] at he ⊢ <;> simp_all

lemma failedWeight_nonneg {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : 0 ≤ failedWeight rows := by
  apply List.sum_nonneg
  intro y hy
  obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
  unfold Row.failed; split
  · exact (h row hrow).1.le
  · exact le_rfl

/-- At a small shape a range with two ends has a small chance, wherever the law is. -/
lemma range_small {p q b : ℝ} (hp : 0 < p) (hpq : p < q) (hb : 0 < b) (c : ℝ) :
    0 < exp (b * (log q - log p)) - 1 ∧
    log (exp (-exp (b * log p + c)) - exp (-exp (b * log q + c))) ≤
      log (exp (b * (log q - log p)) - 1) := by
  have hD0 : 0 < b * (log q - log p) := mul_pos hb (sub_pos.mpr (log_lt_log hp hpq))
  have ev : exp (b * log q + c) = exp (b * log p + c) * exp (b * (log q - log p)) := by
    rw [← exp_add]; congr 1; ring
  have h0 := (range_bounds (c := c) hp hpq hb).1
  rw [ev] at h0 ⊢
  generalize exp (b * log p + c) = u at h0 ⊢
  have hw1 : 0 < exp (b * (log q - log p)) - 1 := by linarith [add_one_lt_exp hD0.ne']
  refine ⟨hw1, log_le_log h0 ?_⟩
  generalize exp (b * (log q - log p)) = w at hw1 ⊢
  have k1 : exp (-(u * w)) = exp (-u) * exp (-(u * (w - 1))) := by
    rw [← exp_add]; congr 1; ring
  have k2 := add_one_le_exp (-(u * (w - 1)))
  have k3 : u * exp (-u) ≤ 1 := by
    have h1 : u ≤ exp u := by linarith [add_one_le_exp u]
    have h2 : exp u * exp (-u) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos (-u)]
  rw [k1]
  have k4 : exp (-u) * (1 - exp (-(u * (w - 1)))) ≤ exp (-u) * (u * (w - 1)) :=
    mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
  nlinarith [mul_le_mul_of_nonneg_right k3 hw1.le]

/-- If a row has two ends, the points above any level have a shape that stays away from 0. -/
lemma shape_from_0 {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) (h2 : ∃ row ∈ rows, row.TwoEnds)
    (hn : ¬OneAgeExplains rows) (K : ℝ) :
    ∃ b0, 0 < b0 ∧ ∀ b c, 0 < b → K ≤ vals rows b c → b0 ≤ b := by
  have fine : ∀ {b}, 0 < b → ∀ row ∈ rows, Fine row b := fun hb _ _ => Or.inl hb
  obtain ⟨⟨C, hC⟩, -⟩ := bounded_above h hw hn
  rcases (failedWeight_nonneg h).eq_or_lt with hN | hN
  · obtain ⟨row, hrow, hrow2⟩ := h2
    have hn0 : 0 < row.n := (h row hrow).1
    have hrl := (h row hrow).2.2
    obtain ⟨p, q, hseen, hp⟩ : ∃ p q, row.seen = .failedBetween p q ∧ 0 < p := by
      rcases hrow2 with ⟨x, hx⟩ | h'
      · exfalso
        have : (rows.map fun _ => (0:ℝ)).sum < (rows.map Row.failed).sum := by
          refine List.sum_lt_sum _ _ (fun row hrow => ?_) ⟨row, hrow, ?_⟩
          · unfold Row.failed; split
            · exact (h row hrow).1.le
            · exact le_rfl
          · simpa [Row.failed, hx] using hn0
        rw [show (rows.map Row.failed).sum = 0 from hN.symm] at this
        simp at this
      · exact h'
    have hpq : p < q := by simp only [hseen] at hrl; exact hrl.2.1
    have hD0 : 0 < log q - log p := sub_pos.mpr (log_lt_log hp hpq)
    set C1 := (rows.map fun row => row.failed * -log row.last).sum with hC1
    have hE := exp_pos ((K - C1) / row.n)
    refine ⟨log (1 + exp ((K - C1) / row.n)) / (log q - log p),
      div_pos (log_pos (by linarith)) hD0, fun b c hb hge => ?_⟩
    obtain ⟨hw1, hsmall⟩ := range_small hp hpq hb c
    have hval : val row b c ≤ base row b + row.n * log (exp (b * (log q - log p)) - 1) := by
      have hbase : base row b = 0 := by simp [base, Row.failed, hseen]
      rw [hbase, zero_add]
      simp only [val, hseen, ite_eq_left hp]
      exact mul_le_mul_of_nonneg_left hsmall hn0.le
    have k := sum_le_one
      (fun row hrow => (val_bounds (h row hrow) (hw row hrow) (fine hb row hrow) c).1) hrow hval
    rw [base_sum, ← hN, zero_mul, zero_add] at k
    have k5 : (K - C1) / row.n ≤ log (exp (b * (log q - log p)) - 1) := by
      rw [div_le_iff₀ hn0]
      have : vals rows b c ≤ C1 + row.n * log (exp (b * (log q - log p)) - 1) := k
      linarith
    rw [div_le_iff₀ hD0, log_le_iff_le_exp (by linarith)]
    have := (le_log_iff_exp_le hw1).mp k5
    linarith
  · refine ⟨exp ((K - C) / failedWeight rows), exp_pos _, fun b c hb hge => ?_⟩
    rw [← le_log_iff_exp_le hb, div_le_iff₀ hN]
    linarith [hC b c (fine hb) hb.le]

lemma box_max {f : ℝ → ℝ → ℝ} {lo hi R : ℝ}
    (hf : ContinuousOn (fun p : ℝ × ℝ => f p.1 p.2) (Icc lo hi ×ˢ Icc (-R) R)) {b0 c0 : ℝ}
    (hb : b0 ∈ Icc lo hi) (hc : c0 ∈ Icc (-R) R) :
    ∃ b c, b ∈ Icc lo hi ∧ ∀ b' c', b' ∈ Icc lo hi → c' ∈ Icc (-R) R → f b' c' ≤ f b c := by
  have hk : IsCompact (Icc lo hi ×ˢ Icc (-R) R) := isCompact_Icc.prod isCompact_Icc
  have hne : (Icc lo hi ×ˢ Icc (-R) R).Nonempty := ⟨(b0, c0), ⟨hb, hc⟩⟩
  obtain ⟨q, hq, hmax⟩ := hk.exists_isMaxOn hne hf
  exact ⟨q.1, q.2, hq.1, fun b' c' h1 h2 => hmax (show (b', c') ∈ _ from ⟨h1, h2⟩)⟩

/-! ## Theorem 2 -/

/-- **A failure at a known age, or a range that starts after the age 0.** Then there is a best answer exactly if no
one age explains every row. (There is only one, by `one_top_no_windows`.) -/
theorem best_iff_no_windows {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) (h2 : ∃ row ∈ rows, row.TwoEnds) :
    (∃ a b, IsBest rows a b) ↔ ¬OneAgeExplains rows := by
  constructor
  · rintro ⟨a, b, hbest⟩ ⟨t, ht, he⟩
    have hb := hbest.2.1
    have k := (best_iff_vals h hw hbest.1 hb).mp hbest (b + 1) (-(b * log a) - 1 * log t) (by linarith)
    exact absurd k (not_le.mpr ((gather_all h hw ht he hb one_pos).2 h2))
  · intro hn
    obtain ⟨-, hbd⟩ := bounded_above h hw hn
    obtain ⟨B, R, hBR⟩ := hbd (vals rows 1 0)
    obtain ⟨b0, hb0, low⟩ := shape_from_0 h hw h2 hn (vals rows 1 0)
    have fine : ∀ {b}, 0 < b → ∀ row ∈ rows, Fine row b := fun hb _ _ => Or.inl hb
    -- so the highest point of a closed box is the highest of all
    have hone := hBR 1 0 (fine one_pos) zero_le_one le_rfl
    have hm1 : (1:ℝ) ∈ Icc b0 B := ⟨low 1 0 one_pos le_rfl, hone.1⟩
    have hm2 : (0:ℝ) ∈ Icc (-R) R := abs_le.mp hone.2
    have hcont : ContinuousOn (fun p : ℝ × ℝ => vals rows p.1 p.2) (Icc b0 B ×ˢ Icc (-R) R) := by
      have hc := (strict_no_windows h hw (twoAges_of h hw hn)).concaveOn.continuousOn
        (isOpen_lt continuous_const continuous_fst)
      have hsub : ∀ p ∈ Icc b0 B ×ˢ Icc (-R) R, 0 < p.1 := fun p hp => lt_of_lt_of_le hb0 hp.1.1
      exact (hc.mono hsub).congr fun p hp => (logLik_eq_vals h hw (hsub p hp) p.2).symm
    obtain ⟨b, c, hbc, hmax⟩ := box_max hcont hm1 hm2
    have hb : 0 < b := lt_of_lt_of_le hb0 hbc.1
    have hK1 : vals rows 1 0 ≤ vals rows b c := hmax 1 0 hm1 hm2
    refine ⟨_, b, best_of_vals h hw hb (c := c) fun b' c' hb' => ?_⟩
    by_cases hlt : vals rows 1 0 ≤ vals rows b' c'
    · have k := hBR b' c' (fine hb') hb'.le hlt
      exact hmax b' c' ⟨low b' c' hb' hlt, k.1⟩ (abs_le.mp k.2)
    · exact (not_le.mp hlt).le.trans hK1

/-! ## Theorem 3 -/

/-- the slope of `logF` -/
noncomputable def slopeF (z : ℝ) : ℝ := exp z / (exp (exp z) - 1)

lemma hasDeriv_logF (z : ℝ) : HasDerivAt logF (slopeF z) z := by
  have hq := one_sub_pos z
  have hp : 0 < exp (exp z) - 1 := by linarith [add_one_lt_exp (exp_pos z).ne', exp_pos z]
  have he : exp (-exp z) * exp (exp z) = 1 := by rw [← exp_add]; simp
  have h1 : HasDerivAt (fun z => 1 - exp (-exp z)) (exp (-exp z) * exp z) z := by
    simpa using ((hasDerivAt_exp z).neg.exp).const_sub 1
  refine (h1.log hq.ne').congr_deriv ?_
  unfold slopeF
  rw [div_eq_div_iff hq.ne' hp.ne']
  linear_combination exp z * he

/-- A strictly concave function is below its tangents. -/
lemma tangent {f : ℝ → ℝ} (hf : StrictConcaveOn ℝ univ f) {m z0 z : ℝ} (hd : HasDerivAt f m z0)
    (hz : z ≠ z0) : f z < f z0 + m * (z - z0) := by
  rcases lt_or_gt_of_ne hz with h | h
  · have k := hf.lt_slope_of_hasDerivAt (mem_univ z) (mem_univ z0) h hd
    rw [slope_def_field, lt_div_iff₀ (sub_pos.mpr h)] at k
    linarith
  · have k := hf.slope_lt_of_hasDerivAt (mem_univ z0) (mem_univ z) h hd
    rw [slope_def_field, div_lt_iff₀ (sub_pos.mpr h)] at k
    linarith

/-- the slope of a censored row's value at the shape 0 and the place `c0`, towards `(b, c)` -/
noncomputable def push (row : Row) (c0 b c : ℝ) : ℝ :=
  (row.found * slopeF c0 - row.alive * exp c0) * (b * log row.last + c - c0)

lemma val_censored {row : Row} (h : row.Legal) (ho : row.OnlyCensored) (b c : ℝ) :
    val row b c = row.found * logF (b * log row.last + c) +
      row.alive * -exp (b * log row.last + c) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact absurd ho id
  | running x => simp only [val, Row.found, Row.alive, Row.last]; split_ifs <;> simp
  | failedBy x => simp [val, Row.found, Row.alive, Row.last]
  | failedBetween p q =>
    have hp : p = 0 := ho
    simp [val, Row.found, Row.alive, Row.last, hp]

lemma weights_nonneg {row : Row} (h : row.Legal) : 0 ≤ row.found ∧ 0 ≤ row.alive := by
  have := h.1
  unfold Row.found Row.alive
  constructor
  · split <;> linarith
  · split
    · split_ifs <;> linarith
    · exact le_rfl

lemma val_tangent {row : Row} (h : row.Legal) (ho : row.OnlyCensored) (c0 b c : ℝ) :
    val row b c ≤ val row 0 c0 + push row c0 b c ∧
      (0 < row.found + row.alive → b * log row.last + c ≠ c0 →
        val row b c < val row 0 c0 + push row c0 b c) := by
  obtain ⟨h1, h2⟩ := weights_nonneg h
  rw [val_censored h ho, val_censored h ho]
  simp only [zero_mul, zero_add, push]
  set z := b * log row.last + c
  by_cases hz : z = c0
  · rw [hz]; exact ⟨by simp, fun _ h => absurd rfl h⟩
  · have t1 := tangent strictConcave_logF (hasDeriv_logF c0) hz
    have t2 : -exp z < -exp c0 + -exp c0 * (z - c0) :=
      tangent strictConcave_logS (hasDerivAt_exp c0).neg hz
    have t1 : logF z < logF c0 + slopeF c0 * (z - c0) := t1
    refine ⟨by nlinarith, fun h12 _ => ?_⟩
    rcases h1.eq_or_lt with h' | h'
    · nlinarith
    · nlinarith

section
variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hw : ∀ row ∈ rows, row.NoWindow)
  (ho : ∀ row ∈ rows, row.OnlyCensored)
include h

lemma censored_weights (hw : ∀ row ∈ rows, row.NoWindow) (ho : ∀ row ∈ rows, row.OnlyCensored)
    (hn : ¬OneAgeExplains rows) :
    0 < (rows.map Row.found).sum ∧ 0 < (rows.map Row.alive).sum := by
  obtain ⟨s, e, -, ⟨r1, hr1, hs0, hs⟩, r2, hr2, he0, he⟩ := two_rows h hw hn
  have z : (rows.map fun _ => (0:ℝ)).sum = 0 := by simp
  constructor
  · rw [← z]
    refine List.sum_lt_sum _ _ (fun row hrow => (weights_nonneg (h row hrow)).1) ⟨r2, hr2, ?_⟩
    have hn2 := (h r2 hr2).1
    have ho2 := ho r2 hr2
    unfold Row.OnlyCensored at ho2
    unfold Row.found
    cases hk : r2.seen <;> simp only [hk] at he ho2 ⊢ <;> assumption
  · rw [← z]
    refine List.sum_lt_sum _ _ (fun row hrow => (weights_nonneg (h row hrow)).2) ⟨r1, hr1, ?_⟩
    have hn1 := (h r1 hr1).1
    have ho1 := ho r1 hr1
    unfold Row.OnlyCensored at ho1
    unfold Row.alive
    cases hk : r1.seen with
    | failedAt x => simp only [hk] at ho1
    | running x =>
      simp only [hk] at hs ⊢
      rw [hs, ite_eq_left hs0]; exact hn1
    | failedBy x => simp only [hk] at hs
    | failedBetween p q =>
      simp only [hk] at hs ho1
      exact absurd (hs.symm.trans ho1) hs0.ne'

omit h in
/-- the same chance of failure at every age that fits best -/
lemma flat_place (hF : 0 < (rows.map Row.found).sum) (hA : 0 < (rows.map Row.alive).sum) :
    ∃ c0, (rows.map Row.found).sum * slopeF c0 = (rows.map Row.alive).sum * exp c0 := by
  set F := (rows.map Row.found).sum
  set A := (rows.map Row.alive).sum
  have h1 : 1 < (F + A) / A := by rw [lt_div_iff₀ hA]; linarith
  refine ⟨log (log ((F + A) / A)), ?_⟩
  unfold slopeF
  rw [exp_log (log_pos h1), exp_log (by linarith)]
  have : (F + A) / A - 1 = F / A := by field_simp; ring
  rw [this]; field_simp

omit h in
lemma push_sum (hF : 0 < (rows.map Row.found).sum) (hA : 0 < (rows.map Row.alive).sum) {c0 : ℝ}
    (hc : (rows.map Row.found).sum * slopeF c0 = (rows.map Row.alive).sum * exp c0) (b c : ℝ) :
    (rows.map fun row => push row c0 b c).sum =
      (rows.map Row.alive).sum * exp c0 * b * (meanLogFound rows - meanLogAlive rows) := by
  have e1 : (rows.map Row.found).sum * meanLogFound rows =
      (rows.map fun row => row.found * log row.last).sum := by
    unfold meanLogFound; field_simp
  have e2 : (rows.map Row.alive).sum * meanLogAlive rows =
      (rows.map fun row => row.alive * log row.last).sum := by
    unfold meanLogAlive; field_simp
  have e3 : (rows.map fun row => push row c0 b c).sum =
      slopeF c0 * b * (rows.map fun row => row.found * log row.last).sum +
      slopeF c0 * (c - c0) * (rows.map Row.found).sum -
      (exp c0 * b * (rows.map fun row => row.alive * log row.last).sum +
      exp c0 * (c - c0) * (rows.map Row.alive).sum) := by
    clear e1 e2 hc hF hA
    induction rows with
    | nil => simp
    | cons row rows ih => simp only [List.map_cons, List.sum_cons, ih]; unfold push; ring
  rw [e3, ← e1, ← e2]
  linear_combination (b * meanLogFound rows + (c - c0)) * hc

include ho in
lemma vals_tangent (c0 b c : ℝ) :
    vals rows b c ≤ vals rows 0 c0 + (rows.map fun row => push row c0 b c).sum ∧
      ((∃ row ∈ rows, 0 < row.found + row.alive ∧ b * log row.last + c ≠ c0) →
        vals rows b c < vals rows 0 c0 + (rows.map fun row => push row c0 b c).sum) := by
  unfold vals
  rw [← List.sum_map_add]
  have k := sum_mean (rows := rows) (f := fun row => val row b c)
    (g := fun row => val row 0 c0 + push row c0 b c)
    fun row hrow => (val_tangent (h row hrow) (ho row hrow) c0 b c).1
  exact ⟨k.1, fun ⟨row, hrow, h1, h2⟩ => k.2 ⟨row, hrow,
    (val_tangent (h row hrow) (ho row hrow) c0 b c).2 h1 h2⟩⟩

omit h in
lemma continuous_logF : Continuous logF :=
  continuous_iff_continuousAt.mpr fun z => (hasDeriv_logF z).continuousAt

include ho in
lemma vals_continuous : Continuous (fun p : ℝ × ℝ => vals rows p.1 p.2) := by
  have e : (fun p : ℝ × ℝ => vals rows p.1 p.2) = fun p => (rows.map fun row =>
      row.found * logF (p.1 * log row.last + p.2) +
        row.alive * -exp (p.1 * log row.last + p.2)).sum := by
    funext p
    unfold vals
    congr 1
    exact List.map_congr_left fun row hrow => val_censored (h row hrow) (ho row hrow) _ _
  rw [e]
  apply continuous_list_sum
  intro row _
  have hz : Continuous fun p : ℝ × ℝ => p.1 * log row.last + p.2 := by fun_prop
  exact (continuous_const.mul (continuous_logF.comp hz)).add
    (continuous_const.mul hz.rexp.neg)

omit h in
lemma val_deriv {row : Row} (hl : row.Legal) (ho : row.OnlyCensored) (c0 : ℝ) :
    HasDerivAt (fun b => val row b c0) (push row c0 1 c0) 0 := by
  have hz : HasDerivAt (fun b : ℝ => b * log row.last + c0) (log row.last) 0 := by
    simpa using ((hasDerivAt_id (0:ℝ)).mul_const (log row.last)).add_const c0
  have e0 : (0:ℝ) * log row.last + c0 = c0 := by ring
  have h1 : HasDerivAt (fun b : ℝ => logF (b * log row.last + c0)) (slopeF c0 * log row.last) 0 := by
    have k := hasDeriv_logF ((0:ℝ) * log row.last + c0)
    have k2 := k.comp (0:ℝ) hz
    rwa [e0] at k2
  have h2 : HasDerivAt (fun b : ℝ => -exp (b * log row.last + c0)) (-(exp c0 * log row.last)) 0 := by
    have k := hz.exp.neg
    rwa [e0] at k
  have e : (fun b => val row b c0) = fun b => row.found * logF (b * log row.last + c0) +
      row.alive * -exp (b * log row.last + c0) := funext fun b => val_censored hl ho b c0
  rw [e]
  refine ((h1.const_mul row.found).add (h2.const_mul row.alive)).congr_deriv ?_
  unfold push; ring

include ho in
/-- the slope in the shape at the shape 0 -/
lemma vals_deriv (c0 : ℝ) :
    HasDerivAt (fun b => vals rows b c0) (rows.map fun row => push row c0 1 c0).sum 0 := by
  induction rows with
  | nil => simpa [vals] using hasDerivAt_const (0:ℝ) (0:ℝ)
  | cons row rows ih =>
    have k1 := val_deriv (h row List.mem_cons_self) (ho row List.mem_cons_self) c0
    have k2 := ih (fun r hr => h r (List.mem_cons_of_mem _ hr))
      fun r hr => ho r (List.mem_cons_of_mem _ hr)
    have e : (fun b => vals (row :: rows) b c0) = fun b => val row b c0 + vals rows b c0 := by
      funext b; simp [vals]
    rw [e, List.map_cons, List.sum_cons]
    exact k1.add k2

include hw ho in
/-- **Every unit was only found failed or still running.** There is a single best answer exactly if no one age
explains every row and the units found failed have the higher mean log age. -/
theorem best_iff_only_censored :
    (∃! p : ℝ × ℝ, IsBest rows p.1 p.2) ↔
      ¬OneAgeExplains rows ∧ meanLogAlive rows < meanLogFound rows := by
  constructor
  · rintro ⟨⟨a, b⟩, hbest, honly⟩
    have hbest : IsBest rows a b := hbest
    have ha := hbest.1
    have hb := hbest.2.1
    have hmax := (best_iff_vals h hw ha hb).mp hbest
    have hn : ¬OneAgeExplains rows := by
      rintro ⟨t, ht, he⟩
      -- the law gathered at `t` is another best answer
      have k := (gather_all h hw ht he (c := -(b * log a)) hb one_pos).1
      have hb1 : 0 < b + 1 := by linarith
      have other := best_of_vals h hw hb1 fun b' c' hb' => (hmax b' c' hb').trans k
      have := congrArg Prod.snd (honly (_, b + 1) other)
      simp at this
    refine ⟨hn, ?_⟩
    by_contra hc
    obtain ⟨hF, hA⟩ := censored_weights h hw ho hn
    obtain ⟨c0, hc0⟩ := flat_place hF hA
    have hle : (rows.map fun row => push row c0 b (-(b * log a))).sum ≤ 0 := by
      rw [push_sum hF hA hc0]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith [not_lt.mp hc])
    -- two different ends cannot both be where the flat law has them
    have hstrict : ∃ row ∈ rows, 0 < row.found + row.alive ∧
        b * log row.last + -(b * log a) ≠ c0 := by
      obtain ⟨s, e, hes, ⟨r1, hr1, hs0, hs⟩, r2, hr2, he0, he⟩ := two_rows h hw hn
      have w1 : 0 < r1.found + r1.alive ∧ r1.last = s := by
        have hn1 := (h r1 hr1).1
        have ho1 := ho r1 hr1
        unfold Row.OnlyCensored at ho1
        unfold Row.found Row.alive Row.last
        cases hk : r1.seen with
        | failedAt x => simp only [hk] at ho1
        | running x => simp only [hk] at hs ⊢; rw [hs, ite_eq_left hs0]; exact ⟨by linarith, rfl⟩
        | failedBy x => simp only [hk] at hs
        | failedBetween p q =>
          simp only [hk] at hs ho1
          exact absurd (hs.symm.trans ho1) hs0.ne'
      have w2 : 0 < r2.found + r2.alive ∧ r2.last = e := by
        have hn2 := (h r2 hr2).1
        have ho2 := ho r2 hr2
        unfold Row.OnlyCensored at ho2
        unfold Row.found Row.alive Row.last
        cases hk : r2.seen with
        | failedAt x => simp only [hk] at ho2
        | running x => simp only [hk] at he
        | failedBy x => simp only [hk] at he ⊢; exact ⟨by linarith, he⟩
        | failedBetween p q => simp only [hk] at he ⊢; exact ⟨by linarith, he⟩
      by_cases k : b * log r1.last + -(b * log a) = c0
      · refine ⟨r2, hr2, w2.1, fun k' => ?_⟩
        rw [w1.2] at k; rw [w2.2] at k'
        have := mul_pos hb (sub_pos.mpr (log_lt_log he0 hes))
        linarith
      · exact ⟨r1, hr1, w1.1, k⟩
    have hbelow := (vals_tangent h ho c0 b (-(b * log a))).2 hstrict
    -- but the flat law is approached
    have hcont : ContinuousAt (fun b' => vals rows b' c0) 0 := (vals_deriv h ho c0).continuousAt
    have near : ∀ᶠ b' in 𝓝[>] (0:ℝ), vals rows b (-(b * log a)) < vals rows b' c0 :=
      (hcont.eventually_const_lt (by linarith)).filter_mono nhdsWithin_le_nhds
    obtain ⟨b', h1, hb'⟩ := (near.and (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
    exact absurd (hmax b' c0 hb') (not_le.mpr h1)
  · rintro ⟨hn, hlt⟩
    obtain ⟨hF, hA⟩ := censored_weights h hw ho hn
    obtain ⟨c0, hc0⟩ := flat_place hF hA
    obtain ⟨-, hbd⟩ := bounded_above h hw hn
    obtain ⟨B, R, hBR⟩ := hbd (vals rows 0 c0)
    have fine : ∀ {b}, 0 ≤ b → ∀ row ∈ rows, Fine row b := by
      intro b hb row hrow
      rcases hb.eq_or_lt with h' | h'
      · exact Or.inr ⟨h'.symm, ho row hrow⟩
      · exact Or.inl h'
    have hone := hBR 0 c0 (fine le_rfl) le_rfl le_rfl
    have hm1 : (0:ℝ) ∈ Icc 0 B := ⟨le_rfl, hone.1⟩
    have hm2 : c0 ∈ Icc (-R) R := abs_le.mp hone.2
    obtain ⟨b, c, hbc, hmax⟩ := box_max (vals_continuous h ho).continuousOn hm1 hm2
    have hK1 : vals rows 0 c0 ≤ vals rows b c := hmax 0 c0 hm1 hm2
    have hall : ∀ b' c', 0 ≤ b' → vals rows b' c' ≤ vals rows b c := by
      intro b' c' hb'
      by_cases hlt : vals rows 0 c0 ≤ vals rows b' c'
      · have k := hBR b' c' (fine hb') hb' hlt
        exact hmax b' c' ⟨hb', k.1⟩ (abs_le.mp k.2)
      · exact (not_le.mp hlt).le.trans hK1
    have hb0 : 0 ≤ b := hbc.1
    have hb : 0 < b := by
      refine lt_of_le_of_ne hb0 fun h0 => ?_
      -- from the flat law the log-likelihood rises
      have k1 := (vals_tangent h ho c0 0 c).1
      rw [push_sum hF hA hc0] at k1
      have hpos : 0 < (rows.map fun row => push row c0 1 c0).sum := by
        rw [push_sum hF hA hc0]
        have := sub_pos.mpr hlt
        positivity
      have h2 := (hasDerivAt_iff_tendsto_slope_zero.mp (vals_deriv h ho c0)).eventually_const_lt hpos
      have h3 : ∀ᶠ t in 𝓝[>] (0:ℝ), 0 < t⁻¹ • (vals rows (0 + t) c0 - vals rows 0 c0) :=
        h2.filter_mono (nhdsWithin_mono _ fun t ht => (ne_of_gt ht))
      obtain ⟨t, h4, ht⟩ := (h3.and (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
      have ht : 0 < t := ht
      rw [zero_add, smul_eq_mul] at h4
      have h5 : 0 < vals rows t c0 - vals rows 0 c0 := 
        (mul_pos_iff_of_pos_left (inv_pos.mpr ht)).mp h4
      have h6 := hall t c0 ht.le
      rw [← h0] at h6
      linarith
    have hbest := best_of_vals h hw hb (c := c) fun b' c' hb' => hall b' c' hb'.le
    refine ⟨(_, b), hbest, ?_⟩
    rintro ⟨a', b'⟩ h'
    obtain ⟨e1, e2⟩ := one_top_no_windows h hw (twoAges_of h hw hn) (IsBest.isTop h') hbest.isTop
    exact Prod.ext e1 e2

end

end Surpyval

#print axioms Surpyval.best_iff_no_windows
#print axioms Surpyval.best_iff_only_censored
