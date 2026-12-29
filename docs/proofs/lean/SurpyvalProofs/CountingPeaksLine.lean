import SurpyvalProofs.CountingPeaksRows
import SurpyvalProofs.TruncatedTiltLaws
import SurpyvalProofs.TruncatedOther

/-!
# The rows of a line on the scale of the statistic

For the table after Theorem 2 of `docs/proofs/counting_peaks.rst`. On the line (the log of the age, say) the density is `exp (w y + η S y)` but for a constant, `S` smooth with a slope that is never 0. Then the density of `T = S y` is
`exp (φ t + η t)`, with `φ (S y) + log |S' y| = w y`, and the rows of the line are rows of `CountingPeaksRows.lean` (`OnScale.lik_eq`). So with `φ` concave the log-likelihood is strictly concave in `η`, but for free rows
(`line_strict`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountingPeaksLine

open CountingPeaksSpread CountingPeaksRows TruncatedTilt

/-- The statistic on the line, and the law of it. -/
structure OnScale (S S' w φ : ℝ → ℝ) : Prop where
  slope : ∀ y, HasStrictDerivAt S (S' y) y
  ne : ∀ y, S' y ≠ 0
  same : ∀ y, φ (S y) + log |S' y| = w y
  conc : ConcaveOn ℝ (range S) φ

variable {S S' w φ : ℝ → ℝ}

lemma OnScale.cont (h : OnScale S S' w φ) : Continuous S := continuous_iff_continuousAt.mpr fun y => (h.slope y).hasDerivAt.continuousAt

lemma OnScale.opens (h : OnScale S S' w φ) : IsOpenMap S := isOpenMap_of_hasStrictDerivAt h.slope h.ne

lemma OnScale.inj (h : OnScale S S' w φ) : Function.Injective S := by
  intro a b hab
  by_contra hne
  have key : ∀ a b, a < b → S a = S b → False := fun a b lt e => by
    obtain ⟨c, -, hc⟩ := exists_hasDerivAt_eq_zero lt h.cont.continuousOn e fun x _ => (h.slope x).hasDerivAt
    exact h.ne c hc
  rcases lt_or_gt_of_ne hne with lt | lt
  · exact key a b lt hab
  · exact key b a lt hab.symm

lemma OnScale.ordConnected (h : OnScale S S' w φ) {E : Set ℝ} (hE : E.OrdConnected) : (S '' E).OrdConnected :=
  (hE.isPreconnected.image S h.cont.continuousOn).ordConnected

/-- The mass of a stretch, on the two scales. -/
lemma OnScale.mass_eq (h : OnScale S S' w φ) {E : Set ℝ} (hE : MeasurableSet E) (η : ℝ) :
    mass (tilt φ η) (S '' E) = ∫ y in E, exp (w y + η * S y) ∧ (IntegrableOn (fun t => exp (tilt φ η t)) (S '' E) ↔ IntegrableOn (fun y => exp (w y + η * S y)) E) := by
  have d : ∀ y ∈ E, HasDerivWithinAt S (S' y) E y := fun y _ => (h.slope y).hasDerivAt.hasDerivWithinAt
  have e : ∀ y, |S' y| • exp (tilt φ η (S y)) = exp (w y + η * S y) := fun y => by
    rw [smul_eq_mul, ← h.same y, tilt, show φ (S y) + log |S' y| + η * S y = log |S' y| + (φ (S y) + η * S y) by ring, exp_add _ (φ (S y) + _), exp_log (abs_pos.mpr (h.ne y))]
  constructor
  · unfold mass
    rw [integral_image_eq_integral_abs_deriv_smul hE d h.inj.injOn]
    exact integral_congr_ae (Eventually.of_forall fun y => e y)
  · rw [integrableOn_image_iff_integrableOn_abs_deriv_smul hE d h.inj.injOn]
    simp only [e]

/-- A row of the line on the scale of the statistic. -/
def toStat (S : ℝ → ℝ) (row : LineRow) : StatRow where
  n := row.n
  seen := match row.seen with
    | .at y => .at (S y)
    | .within p q => .range (S '' stretch p q)
  F := S '' stretch row.l row.r

/-- The row says more than its window. -/
def Says (row : LineRow) : Prop :=
  match row.seen with
  | .at _ => True
  | .within p q => row.l < p ∨ q < row.r

/-- What a row adds on the line. -/
noncomputable def lineAdd (S w : ℝ → ℝ) (η : ℝ) (row : LineRow) : ℝ :=
  row.n * ((match row.seen with
    | .at y => w y + η * S y
    | .within p q => log (∫ y in stretch p q, exp (w y + η * S y))) - log (∫ y in stretch row.l row.r, exp (w y + η * S y)))

lemma stretch_ordConnected (p q : EReal) : (stretch p q).OrdConnected :=
  ⟨fun _ hx _ hy _ hz => ⟨hx.1.trans_le (EReal.coe_le_coe_iff.mpr hz.1), (EReal.coe_le_coe_iff.mpr hz.2).trans_lt hy.2⟩⟩

lemma toStat_legal (h : OnScale S S' w φ) {row : LineRow} (hr : row.Legal) (hs : Says row) : (toStat S row).Legal (range S) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hr⟩ := hr
  have ends : l < r := by
    cases seen with
    | «at» y => exact hr.1.trans_le hr.2
    | within p q => exact hr.1.trans_lt (hr.2.1.trans_le hr.2.2)
  refine ⟨hn, h.opens _ (isOpen_stretch l r), h.ordConnected (stretch_ordConnected l r), (stretch_nonempty ends).image S, image_subset_range _ _, ?_⟩
  cases seen with
  | «at» y => trivial
  | within p q =>
    obtain ⟨h1, h2, h3⟩ := hr
    have sub : stretch p q ⊆ stretch l r := fun y hy => ⟨h1.trans_lt hy.1, hy.2.trans_le h3⟩
    refine ⟨h.opens _ (isOpen_stretch p q), h.ordConnected (stretch_ordConnected p q), (stretch_nonempty h2).image S, image_mono sub, fun e => ?_⟩
    have e : stretch p q = stretch l r := h.inj.image_injective e
    rcases hs with c | c
    · obtain ⟨y, y1, y2⟩ := EReal.lt_iff_exists_real_btwn.mp (lt_min c ends)
      have : y ∈ stretch p q := by rw [e]; exact ⟨y1, y2.trans_le (min_le_right _ _)⟩
      exact absurd this.1 (not_lt.mpr (y2.le.trans (min_le_left _ _)))
    · obtain ⟨y, y1, y2⟩ := EReal.lt_iff_exists_real_btwn.mp (max_lt c ends)
      have : y ∈ stretch p q := by rw [e]; exact ⟨(le_max_right _ _).trans_lt y1, y2⟩
      exact absurd this.2 (not_lt.mpr ((le_max_left _ _).trans y1.le))

lemma toStat_add (h : OnScale S S' w φ) (row : LineRow) : ∃ c, ∀ η, lineAdd S w η row = StatRow.add φ η (toStat S row) + c := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    refine ⟨n * log |S' y|, fun η => ?_⟩
    simp only [lineAdd, StatRow.add, toStat]
    rw [(h.mass_eq (isOpen_stretch l r).measurableSet η).1, ← h.same y, tilt]; ring
  | within p q =>
    refine ⟨0, fun η => ?_⟩
    simp only [lineAdd, StatRow.add, toStat]
    rw [(h.mass_eq (isOpen_stretch l r).measurableSet η).1, (h.mass_eq (isOpen_stretch p q).measurableSet η).1, add_zero]

/-- The log-likelihood of the line and that of the rows on the scale of the statistic are the same but for a constant. -/
lemma OnScale.lik_eq (h : OnScale S S' w φ) (rows : List LineRow) : ∃ c, ∀ η, (rows.map (lineAdd S w η)).sum = statLik φ (rows.map (toStat S)) η + c := by
  induction rows with
  | nil => exact ⟨0, fun η => by simp [statLik]⟩
  | cons r rows ih =>
    obtain ⟨c, hc⟩ := ih
    obtain ⟨c', hc'⟩ := toStat_add h r
    refine ⟨c' + c, fun η => ?_⟩
    simp only [statLik, List.map_cons, List.sum_cons] at hc ⊢
    rw [hc, hc']; ring

lemma OnScale.family (h : OnScale S S' w φ) {H : Set ℝ} (oH : IsOpen H) (hi : ∀ η ∈ H, Integrable fun y => exp (w y + η * S y)) : Family (range S) φ H where
  op := by rw [← image_univ]; exact h.opens _ isOpen_univ
  conc := h.conc
  opH := oH
  int := fun η hη => by rw [← image_univ]; exact ((h.mass_eq MeasurableSet.univ η).2).2 (integrableOn_univ.2 (hi η hη))

/-- **The rows of a line**: strictly concave in `η`, unless each is free on the scale of the statistic. -/
theorem line_strict (h : OnScale S S' w φ) {H : Set ℝ} (oH : IsOpen H) (cH : Convex ℝ H) (hi : ∀ η ∈ H, Integrable fun y => exp (w y + η * S y)) {rows : List LineRow}
    (hr : ∀ row ∈ rows, row.Legal ∧ Says row) (hf : ∃ row ∈ rows, ¬(toStat S row).Free φ) : StrictConcaveOn ℝ H fun η => (rows.map (lineAdd S w η)).sum := by
  obtain ⟨c, hc⟩ := h.lik_eq rows
  have s := strict_unless_free (h.family oH hi) cH (rows := rows.map (toStat S)) (fun row hm => by
    obtain ⟨r, h1, rfl⟩ := List.mem_map.mp hm; exact toStat_legal h (hr r h1).1 (hr r h1).2) (by
    obtain ⟨r, h1, h2⟩ := hf; exact ⟨_, List.mem_map_of_mem h1, h2⟩)
  rw [show (fun η => (rows.map (lineAdd S w η)).sum) = fun η => statLik φ (rows.map (toStat S)) η + c from funext hc]
  exact s.add_const c

/-- If the law of the statistic is a line on no stretch no row is free. -/
lemma not_free (h : OnScale S S' w φ) (sc : StrictConcaveOn ℝ (range S) φ) {row : LineRow} (hr : row.Legal) (hs : Says row) : ¬(toStat S row).Free φ := by
  rintro ⟨-, -, ⟨c, d, lin⟩, -⟩
  obtain ⟨-, oF, cF, ⟨t, ht⟩, FJ, -⟩ := toStat_legal h hr hs
  obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp oF t ht
  have t2 : t + r / 2 ∈ (toStat S row).F := hball (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
  have m := cF.out ht t2 (⟨by linarith, by linarith⟩ : t + r / 4 ∈ Icc t (t + r / 2))
  have := sc.2 (FJ ht) (FJ t2) (by linarith : t ≠ t + r / 2) (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 1 / 2 by norm_num) (by norm_num)
  simp only [smul_eq_mul] at this
  rw [show 1 / 2 * t + 1 / 2 * (t + r / 2) = t + r / 4 by ring, lin _ ht, lin _ t2, lin _ m] at this
  linarith

end Surpyval.CountingPeaksLine

#print axioms Surpyval.CountingPeaksLine.line_strict
