import SurpyvalProofs.CountsDefinitions
import SurpyvalProofs.GeneralBest

/-!
# Laws of a count with one number: one peak

For **Theorems 1 and 5** of `docs/proofs/counts.rst`. `Climber f` is a family of laws of a count, moved by one number `t`, for which `f' y = y * f y - (y + 1) * f (y + 1)`, and `f y / f s` rises with `t` where `s < y`. The Poisson is one in the log of its mean, and the NegativeBinomial, with its size held, in the log of the
odds `(1 - p) / p`.

The chance of a range `s ≤ y ≤ b` then has the slope `s * f s - (b + 1) * f (b + 1)`, as all between cancel (`chance_deriv`). Over the chance itself the first term does not rise, and the second falls. So the log of the chance is strictly concave (`log_chance_concave`): without Lemma 3, and without the theorem of Prékopa that the page uses.

`climber_one_best`: if some row ends and some starts late, there is exactly one best `t`; it is the only place where the slope is 0, and the only top.
-/

open Real Set Filter Topology

namespace Surpyval.CountsOneNumber

open CountsDefinitions

/-- A family of laws of a count, moved by one number. -/
structure Climber (f : ℝ → ℕ → ℝ) : Prop where
  pos : ∀ t y, 0 < f t y
  slope : ∀ t y, HasDerivAt (fun t => f t y) (y * f t y - (y + 1) * f t (y + 1)) t
  grows : ∀ s y, s < y → StrictMono fun t => f t y / f t s
  one : ∀ t, HasSum (f t) 1
  start : Tendsto (fun t => f t 0) atBot (𝓝 1)
  far : ∀ y, Tendsto (fun t => f t y) atTop (𝓝 0)

variable {f : ℝ → ℕ → ℝ} {rows : List Row}

/-! ## The chance of a range -/

lemma sum_range_deriv (h : Climber f) (s : ℕ) (t : ℝ) : HasDerivAt (fun t => ∑ y ∈ Finset.range s, f t y) (-(s * f t s)) t := by
  induction s with
  | zero => simpa using hasDerivAt_const t (0:ℝ)
  | succ s ih =>
    simp only [Finset.sum_range_succ]
    refine (ih.add (h.slope t s)).congr_deriv ?_
    push_cast; ring

/-- The slope of the chance of a range: only its ends count. -/
def endSlope (f : ℝ → ℕ → ℝ) (t : ℝ) (s : ℕ) : ℕ∞ → ℝ
  | ⊤ => s * f t s
  | (b : ℕ) => s * f t s - (b + 1) * f t (b + 1)

lemma chance_fin (f : ℝ → ℕ → ℝ) (t : ℝ) {s b : ℕ} (hsb : s ≤ b) : chance (f t) s (b : ℕ∞) = ∑ y ∈ Finset.range (b + 1), f t y - ∑ y ∈ Finset.range s, f t y := by
  rw [chance_coe, ← Finset.sum_range_add_sum_Ico _ (show s ≤ b + 1 by omega), add_sub_cancel_left]
  congr 1

lemma chance_deriv (h : Climber f) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) (t : ℝ) : HasDerivAt (fun t => chance (f t) s b) (endSlope f t s b) t := by
  induction b with
  | top =>
    refine ((sum_range_deriv h s t).const_sub 1).congr_deriv ?_
    show - -(s * f t s) = s * f t s; ring
  | coe b =>
    have hsb : s ≤ b := by exact_mod_cast hsb
    simp only [chance_fin f _ hsb]
    refine ((sum_range_deriv h (b + 1) t).sub (sum_range_deriv h s t)).congr_deriv ?_
    show _ = s * f t s - (b + 1) * f t (b + 1); push_cast; ring

lemma chance_tail (h : Climber f) (t : ℝ) (s : ℕ) : HasSum (fun y => f t (y + s)) (chance (f t) s ⊤) := by
  rw [chance_top_eq_tsum (h.one t)]
  exact ((summable_nat_add_iff s).2 (h.one t).summable).hasSum

lemma chance_pos (h : Climber f) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) (t : ℝ) : 0 < chance (f t) s b := by
  induction b with
  | top => exact (chance_tail h t s).summable.tsum_pos (fun y => (h.pos t _).le) 0 (h.pos t _) |>.trans_le (chance_tail h t s).tsum_eq.le
  | coe b => exact Finset.sum_pos (fun y _ => h.pos t y) ⟨s, by simpa using hsb⟩

lemma chance_le_one (h : Climber f) (s : ℕ) (b : ℕ∞) (t : ℝ) : chance (f t) s b ≤ 1 := by
  induction b with
  | top =>
    have : 0 ≤ ∑ y ∈ Finset.range s, f t y := Finset.sum_nonneg fun y _ => (h.pos t y).le
    rw [chance_top]; linarith
  | coe b => exact sum_le_hasSum _ (fun y _ => (h.pos t y).le) (h.one t)

/-- The chance of a range that leaves something out is below 1. -/
lemma chance_lt_one (h : Climber f) {s : ℕ} {b : ℕ∞} (hb : 1 ≤ s ∨ b < ⊤) (t : ℝ) : chance (f t) s b < 1 := by
  induction b with
  | top =>
    have hs : 1 ≤ s := hb.resolve_right (lt_irrefl _)
    have : 0 < ∑ y ∈ Finset.range s, f t y := Finset.sum_pos (fun y _ => h.pos t y) ⟨0, Finset.mem_range.2 hs⟩
    rw [chance_top]; linarith
  | coe b =>
    have h1 := sum_le_hasSum (insert (b + 1) (Finset.Icc s b)) (fun y _ => (h.pos t y).le) (h.one t)
    rw [Finset.sum_insert (by simp)] at h1
    have := h.pos t (b + 1)
    rw [chance_coe]; linarith

/-! ## Concave -/

/-- The slope of the log of the chance. -/
noncomputable def logSlope (f : ℝ → ℕ → ℝ) (s : ℕ) (b : ℕ∞) (t : ℝ) : ℝ := endSlope f t s b / chance (f t) s b

lemma log_chance_deriv (h : Climber f) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) (t : ℝ) : HasDerivAt (fun t => log (chance (f t) s b)) (logSlope f s b t) t :=
  (chance_deriv h hsb t).log (chance_pos h hsb t).ne'

/-- The chance over the mass at its start rises. -/
lemma over_start (h : Climber f) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) {t t' : ℝ} (ht : t < t') :
    chance (f t) s b / f t s ≤ chance (f t') s b / f t' s ∧ ((s : ℕ∞) < b → chance (f t) s b / f t s < chance (f t') s b / f t' s) := by
  have term : ∀ y, s ≤ y → f t y / f t s ≤ f t' y / f t' s := by
    intro y hy
    rcases hy.lt_or_eq with h1 | rfl
    · exact (h.grows s y h1 ht).le
    · rw [div_self (h.pos t _).ne', div_self (h.pos t' _).ne']
  induction b with
  | top =>
    have k : chance (f t) s ⊤ / f t s < chance (f t') s ⊤ / f t' s := by
      have a1 := (chance_tail h t s).div_const (f t s)
      have a2 := (chance_tail h t' s).div_const (f t' s)
      exact hasSum_lt (i := 1) (f := fun y => f t (y + s) / f t s) (g := fun y => f t' (y + s) / f t' s) (fun y => term _ (Nat.le_add_left _ _)) (h.grows s (1 + s) (by omega) ht) a1 a2
    exact ⟨k.le, fun _ => k⟩
  | coe b =>
    rw [chance_coe, chance_coe, Finset.sum_div, Finset.sum_div]
    refine ⟨Finset.sum_le_sum fun y hy => term y (Finset.mem_Icc.1 hy).1, fun hlt => ?_⟩
    have hlt : s < b := by exact_mod_cast hlt
    exact Finset.sum_lt_sum (fun y hy => term y (Finset.mem_Icc.1 hy).1) ⟨b, Finset.mem_Icc.2 ⟨hlt.le, le_rfl⟩, h.grows s b hlt ht⟩

/-- The chance over the mass after its end falls. -/
lemma over_end (h : Climber f) {s b : ℕ} (hsb : s ≤ b) {t t' : ℝ} (ht : t < t') : chance (f t') s (b : ℕ∞) / f t' (b + 1) < chance (f t) s (b : ℕ∞) / f t (b + 1) := by
  have term : ∀ y ≤ b, f t' y / f t' (b + 1) < f t y / f t (b + 1) := by
    intro y hy
    have := h.grows y (b + 1) (by omega) ht
    simp only at this
    have h1 := h.pos t y
    have h2 := h.pos t' y
    have h3 := h.pos t (b + 1)
    have h4 := h.pos t' (b + 1)
    rw [div_lt_div_iff₀ h1 h2] at this
    rw [div_lt_div_iff₀ h4 h3]; linarith
  rw [chance_coe, chance_coe, Finset.sum_div, Finset.sum_div]
  exact Finset.sum_lt_sum (fun y hy => (term y (Finset.mem_Icc.1 hy).2).le) ⟨b, Finset.mem_Icc.2 ⟨hsb, le_rfl⟩, term b le_rfl⟩

/-- A range that says something: the slope of the log of its chance falls. -/
lemma logSlope_falls (h : Climber f) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) (hb : 1 ≤ s ∨ b < ⊤) : StrictAnti (logSlope f s b) := by
  intro t t' ht
  have p1 := chance_pos h hsb t
  have p2 := chance_pos h hsb t'
  obtain ⟨k1, k2⟩ := over_start h hsb ht
  have q1 : 0 < chance (f t) s b / f t s := div_pos p1 (h.pos t s)
  have flip : ∀ t, f t s / chance (f t) s b = 1 / (chance (f t) s b / f t s) := fun t => (one_div_div _ _).symm
  have a1 : f t' s / chance (f t') s b ≤ f t s / chance (f t) s b := by rw [flip, flip]; exact one_div_le_one_div_of_le q1 k1
  induction b with
  | top =>
    have hs : 1 ≤ s := hb.resolve_right (lt_irrefl _)
    have a2 : f t' s / chance (f t') s ⊤ < f t s / chance (f t) s ⊤ := by rw [flip, flip]; exact one_div_lt_one_div_of_lt q1 (k2 (ENat.natCast_lt_top s))
    have hs' : (0:ℝ) < s := by exact_mod_cast hs
    show s * f t' s / _ < s * f t s / _
    rw [mul_div_assoc, mul_div_assoc]; exact mul_lt_mul_of_pos_left a2 hs'
  | coe b =>
    have hsb' : s ≤ b := by exact_mod_cast hsb
    have k3 := over_end h hsb' ht
    have q2 : 0 < chance (f t') s (b : ℕ∞) / f t' (b + 1) := div_pos p2 (h.pos t' _)
    have flip' : ∀ t, f t (b + 1) / chance (f t) s (b : ℕ∞) = 1 / (chance (f t) s (b : ℕ∞) / f t (b + 1)) := fun t => (one_div_div _ _).symm
    have a2 : f t (b + 1) / chance (f t) s (b : ℕ∞) < f t' (b + 1) / chance (f t') s (b : ℕ∞) := by rw [flip', flip']; exact one_div_lt_one_div_of_lt q2 k3
    show (s * f t' s - (b + 1) * f t' (b + 1)) / _ < (s * f t s - (b + 1) * f t (b + 1)) / _
    rw [sub_div, sub_div, mul_div_assoc, mul_div_assoc, mul_div_assoc, mul_div_assoc]
    have b1 := mul_le_mul_of_nonneg_left a1 (Nat.cast_nonneg s : (0:ℝ) ≤ s)
    have b2 := mul_lt_mul_of_pos_left a2 (show (0:ℝ) < b + 1 by positivity)
    linarith

/-- The log of the chance of a range that says something is strictly concave. -/
theorem log_chance_concave (h : Climber f) {s : ℕ} {b : ℕ∞} (hsb : (s : ℕ∞) ≤ b) (hb : 1 ≤ s ∨ b < ⊤) : StrictConcaveOn ℝ univ fun t => log (chance (f t) s b) := by
  refine StrictAntiOn.strictConcaveOn_of_deriv convex_univ (fun t _ => (log_chance_deriv h hsb t).continuousAt.continuousWithinAt) ?_
  intro t _ t' _ ht
  rw [(log_chance_deriv h hsb t).deriv, (log_chance_deriv h hsb t').deriv]
  exact logSlope_falls h hsb hb ht

/-! ## All rows -/

/-- Rows without windows. -/
structure PlainRows (rows : List Row) : Prop where
  legal : ∀ r ∈ rows, r.Legal
  plain : ∀ r ∈ rows, r.Plain

lemma tells_plain (h : PlainRows rows) {r : Row} (hr : r ∈ rows) : 1 ≤ r.s ∨ r.b < ⊤ := by
  have h1 := (h.legal r hr).tells
  obtain ⟨h2, h3⟩ := h.plain r hr
  rwa [h2, h3] at h1

lemma share_eq_chance (h : PlainRows rows) {r : Row} (hr : r ∈ rows) (g : ℕ → ℝ) : r.share g = chance g r.s r.b := share_plain (h.plain r hr) g

lemma logLik_eq (h : PlainRows rows) (g : ℕ → ℝ) : logLik rows g = (rows.map fun r => r.n * log (chance g r.s r.b)).sum := by
  unfold logLik; congr 1
  exact List.map_congr_left fun r hr => by rw [share_eq_chance h hr]

/-- The slope of the log-likelihood in `t`. -/
noncomputable def totalSlope (rows : List Row) (f : ℝ → ℕ → ℝ) (t : ℝ) : ℝ := (rows.map fun r => r.n * logSlope f r.s r.b t).sum

lemma total_deriv (h : Climber f) (hr : PlainRows rows) (t : ℝ) : HasDerivAt (fun t => logLik rows (f t)) (totalSlope rows f t) t := by
  have e : (fun t => logLik rows (f t)) = fun t => (rows.map fun r => r.n * log (chance (f t) r.s r.b)).sum := funext fun t => logLik_eq hr _
  rw [e]; unfold totalSlope
  have gen : ∀ l : List Row, (∀ r ∈ l, r ∈ rows) → HasDerivAt (fun t => (l.map fun r => r.n * log (chance (f t) r.s r.b)).sum) (l.map fun r => r.n * logSlope f r.s r.b t).sum t := by
    intro l
    induction l with
    | nil => intro _; simpa using hasDerivAt_const t (0:ℝ)
    | cons r l ih =>
      intro hsub
      simp only [List.map_cons, List.sum_cons]
      exact ((log_chance_deriv h (hr.legal r (hsub r (by simp))).order t).const_mul _).add (ih fun q hq => hsub q (by simp [hq]))
  exact gen rows fun _ h => h

lemma total_concave (h : Climber f) (hr : PlainRows rows) (hne : rows ≠ []) : StrictConcaveOn ℝ univ fun t => logLik rows (f t) := by
  refine StrictAntiOn.strictConcaveOn_of_deriv convex_univ (fun t _ => (total_deriv h hr t).continuousAt.continuousWithinAt) ?_
  intro t _ t' _ ht
  rw [(total_deriv h hr t).deriv, (total_deriv h hr t').deriv]
  obtain ⟨r, hrow⟩ := List.exists_mem_of_ne_nil _ hne
  have each : ∀ r ∈ rows, r.n * logSlope f r.s r.b t' < r.n * logSlope f r.s r.b t := fun r hrow =>
    mul_lt_mul_of_pos_left (logSlope_falls h (hr.legal r hrow).order (tells_plain hr hrow) ht) (hr.legal r hrow).weight
  exact List.sum_lt_sum _ _ (fun r hrow => (each r hrow).le) ⟨r, hrow, each r hrow⟩

/-- One row that falls to minus infinity takes the sum with it, as no row adds more than 0. -/
lemma total_atBot (h : Climber f) (hr : PlainRows rows) {l : Filter ℝ} {r : Row} (hrow : r ∈ rows) (h0 : Tendsto (fun t => chance (f t) r.s r.b) l (𝓝 0)) :
    Tendsto (fun t => logLik rows (f t)) l atBot := by
  have h1 : Tendsto (fun t => r.n * log (chance (f t) r.s r.b)) l atBot := by
    refine Tendsto.const_mul_atBot (hr.legal r hrow).weight (tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨h0, Eventually.of_forall fun t => ?_⟩))
    exact chance_pos h (hr.legal r hrow).order t
  refine tendsto_atBot_mono (fun t => ?_) h1
  rw [logLik_eq hr]
  obtain ⟨l1, l2, rfl⟩ := List.append_of_mem hrow
  have neg : ∀ q ∈ l1 ++ r :: l2, q.n * log (chance (f t) q.s q.b) ≤ 0 := fun q hq =>
    mul_nonpos_of_nonneg_of_nonpos (hr.legal q hq).weight.le (log_nonpos (chance_pos h (hr.legal q hq).order t).le (chance_le_one h _ _ t))
  have part : ∀ l : List Row, (∀ q ∈ l, q ∈ l1 ++ r :: l2) → (l.map fun q => q.n * log (chance (f t) q.s q.b)).sum ≤ 0 := by
    intro l hsub
    refine (List.sum_le_sum (g := fun _ => (0:ℝ)) fun q hq => neg q (hsub q hq)).trans (by simp)
  have := part l1 (by simp +contextual)
  have := part l2 (by simp +contextual)
  simp only [List.map_append, List.sum_append, List.map_cons, List.sum_cons]
  linarith

/-- Some row ends, and some row starts late. -/
def EndsAndStarts (rows : List Row) : Prop := (∃ r ∈ rows, r.Ends) ∧ ∃ r ∈ rows, r.StartsLate

/-- If some row ends and some starts late there is exactly one best `t`; it is the only one with the slope 0, and the only top. -/
theorem climber_one_best (h : Climber f) (hr : PlainRows rows) (he : EndsAndStarts rows) :
    ∃ t₀, Highest (fun t => logLik rows (f t)) univ t₀ ∧ (∀ t, totalSlope rows f t = 0 ↔ t = t₀) ∧ (∀ t, t ≠ t₀ → logLik rows (f t) < logLik rows (f t₀)) ∧
      ∀ t, IsTopOf (fun t => logLik rows (f t)) univ t → t = t₀ := by
  obtain ⟨⟨r1, m1, e1⟩, r2, m2, e2⟩ := he
  have low : Tendsto (fun t => logLik rows (f t)) atBot atBot := by
    refine total_atBot h hr m2 (squeeze_zero (fun t => (chance_pos h (hr.legal r2 m2).order t).le) (fun t => ?_) (by simpa using h.start.const_sub 1))
    -- the chance of a range that starts late leaves 0 out
    have hs : 1 ≤ r2.s := e2
    generalize r2.b = b
    induction b with
    | top =>
      have := Finset.single_le_sum (f := f t) (fun y _ => (h.pos t y).le) (Finset.mem_range.2 (show 0 < r2.s by omega))
      rw [chance_top]; linarith
    | coe b =>
      have h1 := sum_le_hasSum (insert 0 (Finset.Icc r2.s b)) (fun y _ => (h.pos t y).le) (h.one t)
      rw [Finset.sum_insert (by simp; omega)] at h1
      rw [chance_coe]; linarith
  have high : Tendsto (fun t => logLik rows (f t)) atTop atBot := by
    refine total_atBot h hr m1 ?_
    have hb : r1.b < ⊤ := e1
    generalize r1.b = b at hb
    induction b with
    | top => exact (lt_irrefl _ hb).elim
    | coe b => simpa [chance_coe] using tendsto_finsetSum (Finset.Icc r1.s b) fun y _ => h.far y
  have hc := total_concave h hr (List.ne_nil_of_mem m1)
  have cont : Continuous fun t => logLik rows (f t) := continuous_iff_continuousAt.2 fun t => (total_deriv h hr t).continuousAt
  obtain ⟨t₀, h0⟩ := GeneralBest.exists_highest_line cont low high
  refine ⟨t₀, h0, fun t => ?_, fun t ht => GeneralBest.highest_lt (f := fun t => logLik rows (f t)) hc h0 (mem_univ t) ht, fun t ht => GeneralBest.highest_unique hc (GeneralBest.highest_of_top hc.concaveOn ht) h0⟩
  rw [← GeneralBest.highest_iff_slope isOpen_univ hc (fun t _ => total_deriv h hr t) (mem_univ t)]
  exact ⟨fun h1 => GeneralBest.highest_unique hc h1 h0, fun h1 => h1 ▸ h0⟩

end Surpyval.CountsOneNumber

#print axioms Surpyval.CountsOneNumber.log_chance_concave
#print axioms Surpyval.CountsOneNumber.climber_one_best
