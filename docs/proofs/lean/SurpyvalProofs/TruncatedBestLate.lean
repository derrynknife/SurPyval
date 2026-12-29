import SurpyvalProofs.TruncatedBestNear
import SurpyvalProofs.TruncatedLateRatio

/-!
# Every unit entered late: Theorem 7

`docs/proofs/truncated.rst`, Theorem 7 and its mirror image, on the line of `y`: the Normal and the Gumbel on the age, the LogNormal and
the Weibull on its log. Every row is a failure at a known time or a unit still running, no window has an upper limit, and every unit
entered at a finite time. There is a highest point exactly if the mean of the failures is after the middle of the time watched, and no
single time explains every row.

`TruncatedLateRatio.lean` has the half where the failures are early. Here is the other, by Theorem 6 (a), and the mirror image: failures and units
found failed, no lower limit, and a failure may be at the end of its own window.
-/

open Real Set Filter Topology MeasureTheory

set_option linter.unusedSectionVars false

namespace Surpyval.TruncatedBestLate

open TruncatedDefinitions TruncatedRates TruncatedLosses TruncatedLimits TruncatedLimitsRight TruncatedLimitsWhole TruncatedLimitsReached TruncatedLimitsCeiling TruncatedOneTime
  TruncatedFour TruncatedLateRatio TruncatedBestNear

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- As `Late`, but a failure can be at the very start of its window, as in the mirror image of a failure at the end of its own. -/
def LateOr (D : ι → LineRow) : Prop :=
  ∀ i, ∃ l p : ℝ, l ≤ p ∧ 0 < (D i).n ∧ (D i).l = l ∧ (D i).r = ⊤ ∧ ((D i).seen = .at p ∨ ((D i).seen = .within p ⊤ ∧ l < p))

lemma _root_.Surpyval.TruncatedLateRatio.Late.lateOr (h : Late D) : LateOr D := fun i => by
  obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
  exact ⟨l, p, hlp.le, hn, hl, hr, hs.imp_right fun e => ⟨e, hlp⟩⟩

lemma starts_of {row : LineRow} {l p : ℝ} (hs : row.seen = .at p ∨ (row.seen = .within p ⊤ ∧ l < p)) : row.starts = p := by
  rcases hs with e | ⟨e, -⟩ <;> simp [LineRow.starts, e]

lemma seen_of {row : LineRow} {l p : ℝ} (hs : row.seen = .at p ∨ (row.seen = .within p ⊤ ∧ l < p)) : row.seen = .at p ∨ row.seen = .within p ⊤ := hs.imp_right And.left

lemma LateOr.fair (h : LateOr D) (i : ι) : Fair (D i) := by
  obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
  have hp := starts_of hs
  have hq : (p : EReal) ≤ (D i).stops := by rcases hs with e | ⟨e, -⟩ <;> simp [LineRow.stops, e]
  exact ⟨hn, by rw [hl, hp]; exact EReal.coe_le_coe_iff.mpr hlp, by rw [hp]; exact hq, by rw [hr]; exact le_top, by rw [hl, hr]; exact EReal.coe_lt_top l, fun a b e => by
    rcases hs with e' | ⟨e', -⟩ <;> rw [e] at e'
    · exact absurd e' (by simp)
    · obtain ⟨rfl, rfl⟩ := LineSeen.within.inj e'; exact EReal.coe_lt_top p⟩

lemma LateOr.fall (h : LateOr D) : FallAllowed D := fun i e => by
  obtain ⟨l, p, -, -, hl, -⟩ := h i
  exact absurd (hl.symm.trans e) (EReal.coe_ne_bot l)

lemma failed_at {row : LineRow} {p : ℝ} (e : row.seen = .at p) : failed row = row.n := ite_eq_left ⟨p, e⟩
lemma failed_within {row : LineRow} {p q : EReal} (e : row.seen = .within p q) : failed row = 0 := ite_eq_right (by simp [e])

lemma LateOr.watched_nonneg (h : LateOr D) (i : ι) : 0 ≤ watched (D i) := by
  obtain ⟨l, p, hlp, hn, hl, -, hs⟩ := h i
  rw [watched, starts_of hs, hl, EReal.toReal_coe, EReal.toReal_coe]; exact mul_nonneg hn.le (by linarith)

/-- **What the law `exp (-H y)` gives**: `d log H - H T`. -/
lemma fall_late (h : LateOr D) {H : ℝ} (hH : 0 < H) : fallValue D H = (∑ i, failed (D i)) * log H - H * ∑ i, watched (D i) := by
  rw [fallValue, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
  rw [fallAdd, ite_eq_right (by rw [hl]; exact EReal.coe_ne_bot l), watched, starts_of hs, hl, hr, EReal.toReal_coe, EReal.toReal_coe]
  have w : ∀ x : ℝ, log (fallChance H x ⊤) = -(H * x) - log H := fun x => by
    simp only [fallChance, fade_coe, fade_top, sub_zero]; rw [log_div (exp_pos _).ne' hH.ne', log_exp]
  rcases hs with e | ⟨e, -⟩
  · rw [failed_at e, e, w, fallSeen, log_exp]; ring
  · rw [failed_within e, e, fallSeen, w, w]; ring

/-- The best rate is `d / T`, and gives `bestConstant`. -/
lemma fall_late_le (h : LateOr D) (hf : 0 < ∑ i, failed (D i)) (hw : 0 < ∑ i, watched (D i)) {H : ℝ} (hH : 0 < H) : fallValue D H ≤ bestConstant D := by
  rw [fall_late h hH, bestConstant]
  set d := ∑ i, failed (D i)
  set T := ∑ i, watched (D i)
  have k := log_le_sub_one_of_pos (show 0 < H / (d / T) by positivity)
  rw [log_div hH.ne' (by positivity)] at k
  have k' := mul_le_mul_of_nonneg_left k hf.le
  have e : d * (H / (d / T) - 1) = H * T - d := by field_simp
  linarith

lemma fall_late_best (h : LateOr D) (hf : 0 < ∑ i, failed (D i)) (hw : 0 < ∑ i, watched (D i)) :
    fallValue D ((∑ i, failed (D i)) / ∑ i, watched (D i)) = bestConstant D := by
  rw [fall_late h (div_pos hf hw), bestConstant, div_mul_cancel₀ _ hw.ne']

/-- Under `exp (-H y)` from `l` on the mean of `y²` is `l² + 2 l / H + 2 / H²`. -/
lemma mean_sq {H : ℝ} (hH : 0 < H) (l : ℝ) : meanOver H (fun y => y ^ 2) l ⊤ = l ^ 2 + 2 * l / H + 2 / H ^ 2 := by
  rw [meanOver, cut_sub (fun y => (sq_beyond hH y).1) le_top, cut_fall hH le_top, (sq_beyond hH l).2]
  have := (exp_pos (-(H * l))).ne'
  simp only [beyond_top, fallChance, fade_coe, fade_top, sub_zero]; field_simp

/-- **`D_+ = 2 T (ȳ - M)`**, at the best rate. -/
lemma near_late (h : LateOr D) (hf : 0 < ∑ i, failed (D i)) (hw : 0 < ∑ i, watched (D i)) :
    nearSum ((∑ i, failed (D i)) / ∑ i, watched (D i)) 0 (fun y => y ^ 2) D = 2 * (∑ i, watched (D i)) * (failMean D - middle D) := by
  set d := ∑ i, failed (D i) with hd
  set T := ∑ i, watched (D i) with hT
  have hH : 0 < d / T := div_pos hf hw
  have row : ∀ i, nearAdd (d / T) 0 (fun y => y ^ 2) (D i) = -2 * ((D i).n * ∫ v in (D i).l.toReal..(D i).starts.toReal, v) - 2 / (d / T) * watched (D i) +
      2 / (d / T) * (failed (D i) * (D i).starts.toReal) + 2 / (d / T) ^ 2 * failed (D i) := fun i => by
    obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
    rw [nearAdd, ite_eq_right (by rw [hl]; exact EReal.coe_ne_bot l), watched, starts_of hs, hl, hr, EReal.toReal_coe, EReal.toReal_coe, integral_id, mean_sq hH]
    rcases hs with e | ⟨e, -⟩
    · rw [failed_at e, e, meanSeen]; ring
    · rw [failed_within e, e, meanSeen, mean_sq hH]; ring
  rw [nearSum, Finset.sum_congr rfl fun i _ => row i, Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    ← Finset.mul_sum, ← Finset.mul_sum, ← hd, ← hT, failMean, middle, ← hd, ← hT]
  field_simp; ring

/-- **A member above the best constant hazard**, for the normal and the smallest value's law, if the failures' mean is after the middle of the time watched. -/
lemma above_constant {F : Family} (hF : F = .normal ∨ F = .smallest) (h : LateOr D) (hf : 0 < ∑ i, failed (D i)) (hw : 0 < ∑ i, watched (D i))
    (hm : middle D < failMean D) : ∃ a b, 0 < a ∧ bestConstant D < F.law.lik D a b := by
  have hH := div_pos hf hw
  have pos : 0 < nearSum ((∑ i, failed (D i)) / ∑ i, watched (D i)) (pull F) (look ((∑ i, failed (D i)) / ∑ i, watched (D i)) F) D := by
    have e := near_late h hf hw
    have : 0 < 2 * (∑ i, watched (D i)) * (failMean D - middle D) := mul_pos (by positivity) (sub_pos.mpr hm)
    rcases hF with rfl | rfl <;> · simp only [pull, look]; rw [e]; exact this
  obtain ⟨a, b, ha, k⟩ := (beside hH F).beside_above hH h.fair h.fall pos
  exact ⟨a, b, ha, by rwa [fall_late_best h hf hw] at k⟩

/-- **No member reaches it** if the mean is not after the middle. -/
lemma below_constant {L : Law} (hB : Bends L) (h : LateOr D) (hf : 0 < ∑ i, failed (D i)) (hw : 0 < ∑ i, watched (D i)) (hm : failMean D ≤ middle D) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    L.lik D a b < bestConstant D := by
  set M := middle D with hM
  obtain ⟨s, t, ht, h1, h2⟩ := hB (a * M + b)
  set d := ∑ i, failed (D i) with hd
  set T := ∑ i, watched (D i) with hT
  set g := a * haz L (a * M + b) with hg
  have g0 : 0 < g := mul_pos ha (haz_pos _)
  have S : ∀ z, 0 < 1 - L.F z := fun z => sub_pos.mpr (L.F_lt_one z)
  let bound : ι → ℝ := fun i => failed (D i) * log g + t * a * (failed (D i) * (D i).starts.toReal - M * failed (D i)) - g * watched (D i) -
      a * (s * a) * ((D i).n * (∫ v in (D i).l.toReal..(D i).starts.toReal, v) - M * watched (D i))
  have row : ∀ i, L.add a b (D i) ≤ bound i ∧ (0 < watched (D i) → L.add a b (D i) < bound i) := fun i => by
    obtain ⟨l, p, hlp, hn, hl, hR, hs⟩ := h i
    have hp := starts_of hs
    have f0 : 0 ≤ failed (D i) := by unfold failed; split_ifs; exacts [hn.le, le_rfl]
    have ea : L.add a b (D i) = failed (D i) * log (a * haz L (a * p + b)) - (D i).n * rise L a b l p := by
      have w : L.chance a b l ⊤ = 1 - L.F (a * l + b) := by simp [Law.chance]
      unfold Law.add
      rw [hl, hR, w]
      rcases hs with e | ⟨e, -⟩
      · have e1 : L.seen a b (D i).seen = a * haz L (a * p + b) * (1 - L.F (a * p + b)) := by rw [e]; simp only [Law.seen, Law.dens, haz]; field_simp [(S (a * p + b)).ne']
        rw [e1, log_mul (mul_pos ha (haz_pos _)).ne' (S _).ne', failed_at e]; unfold rise; ring
      · have e1 : L.seen a b (D i).seen = 1 - L.F (a * p + b) := by rw [e]; simp [Law.seen, Law.chance]
        rw [e1, failed_within e]; unfold rise; ring
    have k1 : a * (haz L (a * M + b) * (p - l) + s * a * ((p ^ 2 - l ^ 2) / 2 - M * (p - l))) ≤ rise L a b l p ∧
        (l < p → a * (haz L (a * M + b) * (p - l) + s * a * ((p ^ 2 - l ^ 2) / 2 - M * (p - l))) < rise L a b l p) := by
      refine ⟨?_, fun hlt => falls_more h1 (b := b) ha rfl hlt⟩
      rcases hlp.eq_or_lt with e | hlt
      · rw [e]; simp [rise]
      · exact (falls_more h1 (b := b) ha rfl hlt).le
    have k3 : log (a * haz L (a * p + b)) ≤ log g + t * a * (p - M) := by
      have k2 := h2 (a * p + b)
      rw [hg, log_mul ha.ne' (haz_pos _).ne', log_mul ha.ne' (haz_pos _).ne']; linarith
    have k4 := mul_le_mul_of_nonneg_left k3 f0
    have eb : bound i = failed (D i) * (log g + t * a * (p - M)) - (D i).n * (a * (haz L (a * M + b) * (p - l) + s * a * ((p ^ 2 - l ^ 2) / 2 - M * (p - l)))) := by
      simp only [bound]; rw [watched, hp, hl, EReal.toReal_coe, EReal.toReal_coe, integral_id, hg]; ring
    rw [ea, eb]
    refine ⟨?_, fun hw' => ?_⟩
    · have := mul_le_mul_of_nonneg_left k1.1 hn.le; linarith
    · have hlt : l < p := by
        rw [watched, hp, hl, EReal.toReal_coe, EReal.toReal_coe] at hw'
        exact sub_pos.mp ((mul_pos_iff_of_pos_left hn).mp hw')
      have := mul_lt_mul_of_pos_left (k1.2 hlt) hn; linarith
  obtain ⟨j, -, hj⟩ : ∃ j ∈ Finset.univ, 0 < watched (D j) := by
    by_contra hc
    push Not at hc
    exact absurd hw (not_lt.mpr (Finset.sum_nonpos hc))
  have total : ∑ i, L.add a b (D i) < ∑ i, bound i := Finset.sum_lt_sum (fun i _ => (row i).1) ⟨j, Finset.mem_univ j, (row j).2 hj⟩
  simp only [bound] at total
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum,
    Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← hd, ← hT] at total
  have m1 : ∑ i, (D i).n * (∫ v in (D i).l.toReal..(D i).starts.toReal, v) = M * T := by rw [hM, middle, div_mul_cancel₀ _ hw.ne']
  have m2 : ∑ i, failed (D i) * (D i).starts.toReal ≤ M * d := by rw [failMean, div_le_iff₀ hf] at hm; exact hm
  rw [m1, sub_self, mul_zero, sub_zero] at total
  have m3 : t * a * (∑ i, failed (D i) * (D i).starts.toReal - M * d) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
  have k := log_le_sub_one_of_pos (show 0 < g / (d / T) by positivity)
  rw [log_div g0.ne' (by positivity)] at k
  have k' := mul_le_mul_of_nonneg_left k hf.le
  have e : d * (g / (d / T) - 1) = g * T - d := by field_simp
  unfold bestConstant Law.lik
  rw [← hd, ← hT]; linarith

/-- `B` for data of which the mirror image, or they themselves, are late. -/
lemma top_late (h : LateOr D) (hf : 0 < ∑ i, failed (D i)) (hw : 0 < ∑ i, watched (D i)) :
    IsLUB {x : EReal | FallAllowed D ∧ ∃ H : ℝ, 0 < H ∧ x = (fallValue D H : ℝ)} (bestConstant D : ℝ) := by
  refine ⟨?_, fun y hy => hy ⟨h.fall, _, div_pos hf hw, by rw [fall_late_best h hf hw]⟩⟩
  rintro x ⟨-, H, hH, rfl⟩
  exact EReal.coe_le_coe_iff.mpr (fall_late_le h hf hw hH)

lemma failed_pos (h : LateOr D) (hk : SomeKnown D) : 0 < ∑ i, failed (D i) := by
  obtain ⟨i, y, e⟩ := hk
  have hn : ∀ i, 0 < (D i).n := fun i => by obtain ⟨l, p, -, hn, -⟩ := h i; exact hn
  exact Finset.sum_pos' (fun i _ => by unfold failed; split_ifs; exacts [(hn i).le, le_rfl]) ⟨i, Finset.mem_univ i, by rw [failed_at e]; exact hn i⟩

/-! ## Late entry -/

lemma late_data (h : Late D) (hk : SomeKnown D) : Data D where
  legal i := by
    obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
    refine ⟨hn, ?_⟩
    rcases hs with e | e <;> rw [e, hl, hr]
    · exact ⟨EReal.coe_lt_coe_iff.mpr hlp, le_top⟩
    · exact ⟨(EReal.coe_lt_coe_iff.mpr hlp).le, EReal.coe_lt_top p, le_rfl⟩
  speaks i := by
    obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
    rw [LineRow.Says]
    rcases hs with e | e <;> rw [e]
    · trivial
    · exact Or.inl (by rw [hl]; exact EReal.coe_lt_coe_iff.mpr hlp)
  nonempty := ⟨hk.choose⟩

/-- A failure at a known time inside its window has both ends inside. -/
lemma apart_of {i : ι} {y : ℝ} (e : (D i).seen = .at y) (h1 : (D i).l < y) (h2 : (y : EReal) < (D i).r) (hn : ¬∃ t : ℝ, Explains D t) : firstEnd D < lastStart D := by
  have s : (y : EReal) ≤ lastStart D := by
    refine le_trans (le_of_eq ?_) (le_iSup (fun i => insideStart (D i)) i)
    simp [insideStart, LineRow.starts, e, h1]
  have t : firstEnd D ≤ y := by
    refine (iInf_le (fun i => insideEnd (D i)) i).trans (le_of_eq ?_)
    simp [insideEnd, LineRow.stops, e, h2]
  by_contra hc
  exact hn ⟨y, (not_lt.mp hc).trans t, s.trans (not_lt.mp hc)⟩

lemma late_watched (h : Late D) (hk : SomeKnown D) : 0 < ∑ i, watched (D i) := Finset.sum_pos (fun i _ => watched_pos h i) ⟨hk.choose, Finset.mem_univ _⟩

/-- **The highest limit** where every unit entered late, with a failure at a known time, and no single time explains every row: that of the best constant hazard. -/
lemma late_limit (h : Late D) (hk : SomeKnown D) (ht : ¬∃ t : ℝ, Explains D t) : NoTime D ∧ limitTop D = (bestConstant D : ℝ) := by
  have hf := failed_pos h.lateOr hk
  have hw := late_watched h hk
  have hD := late_data h hk
  obtain ⟨i, y, e⟩ := hk
  have own := hD.legal i
  have hr : (D i).r = ⊤ := by obtain ⟨l, p, -, -, -, hr, -⟩ := h i; exact hr
  have hl : (D i).l < y := by have := own.2; rw [e] at this; exact this.1
  refine ⟨Or.inl (apart_of e hl (by rw [hr]; exact EReal.coe_lt_top y) ht), IsLUB.sSup_eq ?_⟩
  have eq : limitValues D = {x : EReal | FallAllowed D ∧ ∃ H : ℝ, 0 < H ∧ x = (fallValue D H : ℝ)} := by
    refine Subset.antisymm ?_ fun x hx => Or.inr (Or.inl hx)
    rintro x ((⟨c, hc, -⟩ | ⟨hA, -⟩) | (hx | ⟨hA, -⟩))
    · exact absurd ⟨i, y, e⟩ hc.2.2
    · exact absurd hr (hA i y y (by simp [LineRow.starts, e]) (by simp [LineRow.stops, e])).2
    · exact hx
    · have := hA i (by simp [mirror, LineRow.flip, hr])
      rw [mirror, flip_starts, LineRow.stops, e, ← EReal.coe_neg] at this
      exact absurd this (EReal.coe_ne_bot _)
  rw [eq]; exact top_late h.lateOr hf hw

/-- **For all seven families**: a highest point is there exactly if no single time explains every row and some member is as high as the best constant hazard. -/
theorem late_reaches_iff (F : Family) (h : Late D) (hk : SomeKnown D) :
    F.law.HasBest D ↔ (¬∃ t : ℝ, Explains D t) ∧ ∃ a b, 0 < a ∧ bestConstant D ≤ F.law.lik D a b := by
  have hD := late_data h hk
  by_cases ht : ∃ t : ℝ, Explains D t
  · obtain ⟨t, ht'⟩ := ht
    exact ⟨fun hb => absurd hb (families_no_best_of_one_time F hD ht' (Or.inr hk)), fun hc => absurd ⟨t, ht'⟩ hc.1⟩
  obtain ⟨hN, top⟩ := late_limit h hk ht
  have lev : LevAllowed F D := fun _ i y _ => by obtain ⟨l, p, -, -, -, hr, -⟩ := h i; rw [hr]; exact EReal.coe_lt_top y
  rw [best_iff_limits F lev hD hN, top]
  simp only [EReal.coe_le_coe_iff, ht, not_false_eq_true, true_and]

/-- **Theorem 7** of truncated.rst. For the Normal and the Gumbel on the age, the LogNormal and the Weibull on its log: failures at known times, one at least, and units still
running, all entered at finite times, no window with an upper limit. There is a highest point exactly if the mean of the failures is after the middle of the time watched and no
single time explains every row. -/
theorem late_best_iff {F : Family} (hF : F = .normal ∨ F = .smallest) (h : Late D) (hk : SomeKnown D) :
    F.law.HasBest D ↔ middle D < failMean D ∧ ¬∃ t : ℝ, Explains D t := by
  have hf := failed_pos h.lateOr hk
  have hw := late_watched h hk
  have hB : Bends F.law := by rcases hF with rfl | rfl; exacts [normal_bends, smallest_bends]
  rw [late_reaches_iff F h hk, and_comm]
  refine and_congr_left fun _ => ⟨?_, fun hm => ?_⟩
  · rintro ⟨a, b, ha, k⟩
    exact not_le.mp fun hm => absurd k (not_le.mpr (below_constant hB h.lateOr hf hw hm ha b))
  · obtain ⟨a, b, ha, k⟩ := above_constant hF h.lateOr hf hw hm
    exact ⟨a, b, ha, k.le⟩

/-! ## One peak for the Weibull and the Gumbel -/

/-- Failures at known times and units still running, no upper limits; a unit entered at any time, or was watched from the start. -/
def Forward (D : ι → LineRow) : Prop := ∀ i, ∃ p : ℝ, (D i).l < p ∧ 0 < (D i).n ∧ (D i).r = ⊤ ∧ ((D i).seen = .at p ∨ (D i).seen = .within p ⊤)

/-- A function at an end, and 0 at infinity. -/
def atEnd (f : ℝ → ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 0
  | (x : ℝ) => f x

@[simp] lemma atEnd_bot (f : ℝ → ℝ) : atEnd f ⊥ = 0 := rfl
@[simp] lemma atEnd_top (f : ℝ → ℝ) : atEnd f ⊤ = 0 := rfl
@[simp] lemma atEnd_coe (f : ℝ → ℝ) (x : ℝ) : atEnd f (x : EReal) = f x := rfl

lemma smallest_add {row : LineRow} {p : ℝ} (hl : row.l < p) (hr : row.r = ⊤) (hs : row.seen = .at p ∨ row.seen = .within p ⊤) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    smallest.add a b row = failed row * (log a + (a * p + b)) - row.n * (exp (a * p + b) - atEnd (fun x => exp (a * x + b)) row.l) := by
  have w : log (smallest.chance a b row.l ⊤) = -atEnd (fun x => exp (a * x + b)) row.l := by
    generalize row.l = l at hl
    induction l with
    | top => exact absurd hl not_top_lt
    | bot => simp [Law.chance]
    | coe l => simp [Law.chance, smallest]
  unfold Law.add
  rw [hr, w]
  rcases hs with e | e
  · rw [failed_at e, e]; simp only [Law.seen, Law.dens, smallest]
    rw [log_mul ha.ne' (by positivity), log_mul (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp]; ring
  · rw [failed_within e, e]; simp only [Law.seen, Law.chance, Law.upTo_top, Law.upTo_coe, smallest, sub_sub_cancel, log_exp]; ring

/-- `exp (a v + θ)` over a stretch, `θ = log a + b`, lies above its tangent in `(a, θ)`. -/
lemma growth_tangent {a0 b0 a1 b1 p : ℝ} (h0 : 0 < a0) (h1 : 0 < a1) (hne : (a1, b1) ≠ (a0, b0)) {l : EReal} (hl : l < p) :
    let c := 1 + (log a1 + b1 - (log a0 + b0)) - (a1 - a0) / a0
    exp (a0 * p + b0) * (c + (a1 - a0) * p) - atEnd (fun x => exp (a0 * x + b0) * (c + (a1 - a0) * x)) l < exp (a1 * p + b1) - atEnd (fun x => exp (a1 * x + b1)) l := by
  intro c
  let g : ℝ → ℝ := fun v => exp (a1 * v + b1) - exp (a0 * v + b0) * (c + (a1 - a0) * v)
  have d : ∀ v, HasDerivAt g (exp (a1 * v + (log a1 + b1)) - exp (a0 * v + (log a0 + b0)) * (1 + ((a1 * v + (log a1 + b1)) - (a0 * v + (log a0 + b0))))) v := fun v => by
    have e1 := (((hasDerivAt_id v).const_mul a1).add_const b1).exp
    have e0 := (((hasDerivAt_id v).const_mul a0).add_const b0).exp
    have e2 := ((hasDerivAt_id v).const_mul (a1 - a0)).const_add c
    refine (e1.sub (e0.mul e2)).congr_deriv ?_
    have x1 : exp (a1 * v + (log a1 + b1)) = a1 * exp (a1 * v + b1) := by rw [show a1 * v + (log a1 + b1) = log a1 + (a1 * v + b1) by ring, exp_add, exp_log h1]
    have x0 : exp (a0 * v + (log a0 + b0)) = a0 * exp (a0 * v + b0) := by rw [show a0 * v + (log a0 + b0) = log a0 + (a0 * v + b0) by ring, exp_add, exp_log h0]
    rw [x1, x0]; simp only [id, c]; field_simp; ring
  have nn : ∀ v, 0 ≤ exp (a1 * v + (log a1 + b1)) - exp (a0 * v + (log a0 + b0)) * (1 + ((a1 * v + (log a1 + b1)) - (a0 * v + (log a0 + b0)))) ∧
      (a1 * v + (log a1 + b1) ≠ a0 * v + (log a0 + b0) → 0 < exp (a1 * v + (log a1 + b1)) - exp (a0 * v + (log a0 + b0)) * (1 + ((a1 * v + (log a1 + b1)) - (a0 * v + (log a0 + b0))))) := fun v => by
    generalize a1 * v + (log a1 + b1) = x
    generalize a0 * v + (log a0 + b0) = y
    have e : exp x = exp y * exp (x - y) := by rw [← exp_add]; congr 1; ring
    have py := exp_pos y
    rw [e]
    refine ⟨?_, fun hxy => ?_⟩
    · have := add_one_le_exp (x - y); nlinarith
    · have := add_one_lt_exp (sub_ne_zero.mpr hxy); nlinarith
  have cg : Continuous g := continuous_iff_continuousAt.mpr fun v => (d v).continuousAt
  -- the two lines meet once at most
  have mono : StrictMono g := by
    by_cases ha : a1 = a0
    · have hb : b1 ≠ b0 := fun hb => hne (by rw [ha, hb])
      refine strictMono_of_deriv_pos fun v => ?_
      rw [(d v).deriv]; exact (nn v).2 (by rw [ha]; intro hc; exact hb (by linarith))
    · set m := ((log a0 + b0) - (log a1 + b1)) / (a1 - a0) with hm
      have ne : ∀ v, v ≠ m → a1 * v + (log a1 + b1) ≠ a0 * v + (log a0 + b0) := fun v hv hc => hv (by
        rw [hm, eq_div_iff (sub_ne_zero.mpr ha)]; linarith)
      have m1 : StrictMonoOn g (Iic m) := strictMonoOn_of_deriv_pos (convex_Iic m) cg.continuousOn fun v hv => by
        rw [interior_Iic] at hv; rw [(d v).deriv]; exact (nn v).2 (ne v (ne_of_lt hv))
      have m2 : StrictMonoOn g (Ici m) := strictMonoOn_of_deriv_pos (convex_Ici m) cg.continuousOn fun v hv => by
        rw [interior_Ici] at hv; rw [(d v).deriv]; exact (nn v).2 (ne v (ne_of_gt hv))
      exact m1.Iic_union_Ici m2
  induction l with
  | top => exact absurd hl not_top_lt
  | coe l =>
    have := mono (EReal.coe_lt_coe_iff.mp hl)
    simp only [g] at this
    simp only [atEnd_coe]; linarith
  | bot =>
    -- far before everything `g` is 0
    have z : ∀ a b : ℝ, 0 < a → Tendsto (fun v : ℝ => a * v + b) atBot atBot := fun a b ha => tendsto_atBot_add_const_right _ _ (tendsto_id.const_mul_atBot ha)
    have lim : Tendsto g atBot (𝓝 0) := by
      have t1 := tendsto_exp_atBot.comp (z a1 b1 h1)
      have t0 := tendsto_exp_atBot.comp (z a0 b0 h0)
      have t2 : Tendsto (fun v : ℝ => exp (a0 * v + b0) * v) atBot (𝓝 0) := by
        have k := ((tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp (tendsto_neg_atBot_atTop.const_mul_atTop h0)).const_mul (-(exp b0) / a0)
        rw [mul_zero] at k
        refine k.congr fun v => ?_
        simp only [Function.comp, pow_one]; rw [exp_add, show -(a0 * -v) = a0 * v by ring]; field_simp
      have := t1.sub ((t0.mul_const c).add (t2.mul_const (a1 - a0)))
      simp only [zero_mul, add_zero, sub_zero] at this
      exact this.congr fun v => by simp only [g, Function.comp]; ring
    have h2 : 0 ≤ g (p - 1) := le_of_tendsto lim (by filter_upwards [eventually_le_atBot (p - 1)] with v hv using mono.monotone hv)
    have h3 := h2.trans_lt (mono (show p - 1 < p by linarith))
    simp only [g] at h3
    simp only [atEnd_bot]; linarith

/-- **Theorem 7, the Weibull and the Gumbel have one peak at most**, also where some units were watched from the start: a point at which both slopes are 0 is above all others. -/
theorem forward_flat_best (h : Forward D) (hk : SomeKnown D) {a0 b0 : ℝ} (h0 : 0 < a0) (ha : HasDerivAt (fun a => smallest.lik D a b0) 0 a0) (hb : HasDerivAt (fun b => smallest.lik D a0 b) 0 b0)
    {a1 b1 : ℝ} (h1 : 0 < a1) (hne : (a1, b1) ≠ (a0, b0)) : smallest.lik D a1 b1 < smallest.lik D a0 b0 := by
  choose p hl hn hr hs using h
  have eq : ∀ a b, 0 < a → smallest.lik D a b = ∑ i, (failed (D i) * (log a + (a * p i + b)) - (D i).n * (exp (a * p i + b) - atEnd (fun x => exp (a * x + b)) (D i).l)) :=
    fun a b ha => Finset.sum_congr rfl fun i _ => smallest_add (hl i) (hr i) (hs i) ha b
  -- the slopes in `b` and in `a`
  have db : ∑ i, (failed (D i) - (D i).n * (exp (a0 * p i + b0) - atEnd (fun x => exp (a0 * x + b0)) (D i).l)) = 0 := by
    have : HasDerivAt (fun b => smallest.lik D a0 b) (∑ i, (failed (D i) - (D i).n * (exp (a0 * p i + b0) - atEnd (fun x => exp (a0 * x + b0)) (D i).l))) b0 := by
      rw [show (fun b => smallest.lik D a0 b) = fun b => _ from funext fun b => eq a0 b h0]
      refine HasDerivAt.fun_sum fun i _ => ?_
      have e : ∀ x : ℝ, HasDerivAt (fun b => exp (a0 * x + b)) (exp (a0 * x + b0)) b0 := fun x => by simpa using ((hasDerivAt_id b0).const_add (a0 * x)).exp
      have e2 : HasDerivAt (fun b => atEnd (fun x => exp (a0 * x + b)) (D i).l) (atEnd (fun x => exp (a0 * x + b0)) (D i).l) b0 := by
        generalize (D i).l = l
        induction l with
        | bot => exact hasDerivAt_const _ _
        | top => exact hasDerivAt_const _ _
        | coe l => exact e l
      have e3 := (((hasDerivAt_id b0).const_add (a0 * p i)).const_add (log a0)).const_mul (failed (D i))
      exact (e3.sub (((e (p i)).sub e2).const_mul _)).congr_deriv (by ring)
    exact this.unique hb
  have da : ∑ i, (failed (D i) * (1 / a0 + p i) - (D i).n * (p i * exp (a0 * p i + b0) - atEnd (fun x => x * exp (a0 * x + b0)) (D i).l)) = 0 := by
    have : HasDerivAt (fun a => smallest.lik D a b0) (∑ i, (failed (D i) * (1 / a0 + p i) - (D i).n * (p i * exp (a0 * p i + b0) - atEnd (fun x => x * exp (a0 * x + b0)) (D i).l))) a0 := by
      have ev : (fun a => smallest.lik D a b0) =ᶠ[𝓝 a0] fun a => ∑ i, (failed (D i) * (log a + (a * p i + b0)) - (D i).n * (exp (a * p i + b0) - atEnd (fun x => exp (a * x + b0)) (D i).l)) :=
        (Ioi_mem_nhds h0 |> Filter.eventually_of_mem) fun a ha => eq a b0 ha
      refine HasDerivAt.congr_of_eventuallyEq ?_ ev
      refine HasDerivAt.fun_sum fun i _ => ?_
      have e : ∀ x : ℝ, HasDerivAt (fun a => exp (a * x + b0)) (x * exp (a0 * x + b0)) a0 := fun x => by
        refine (((hasDerivAt_id a0).mul_const x).add_const b0).exp.congr_deriv ?_
        simp only [id]; ring
      have e2 : HasDerivAt (fun a => atEnd (fun x => exp (a * x + b0)) (D i).l) (atEnd (fun x => x * exp (a0 * x + b0)) (D i).l) a0 := by
        generalize (D i).l = l
        induction l with
        | bot => exact hasDerivAt_const _ _
        | top => exact hasDerivAt_const _ _
        | coe l => exact e l
      have e3 := ((Real.hasDerivAt_log h0.ne').add (((hasDerivAt_id a0).mul_const (p i)).add_const b0)).const_mul (failed (D i))
      exact (e3.sub (((e (p i)).sub e2).const_mul _)).congr_deriv (by rw [one_mul, one_div])
    exact this.unique ha
  set c := 1 + (log a1 + b1 - (log a0 + b0)) - (a1 - a0) / a0 with hc
  have row : ∀ i, failed (D i) * (log a1 + (a1 * p i + b1)) - (D i).n * (exp (a1 * p i + b1) - atEnd (fun x => exp (a1 * x + b1)) (D i).l) <
      failed (D i) * (log a1 + (a1 * p i + b1)) - (D i).n * (c * (exp (a0 * p i + b0) - atEnd (fun x => exp (a0 * x + b0)) (D i).l) +
        (a1 - a0) * (p i * exp (a0 * p i + b0) - atEnd (fun x => x * exp (a0 * x + b0)) (D i).l)) := fun i => by
    have k := growth_tangent h0 h1 hne (hl i)
    have e : atEnd (fun x => exp (a0 * x + b0) * (c + (a1 - a0) * x)) (D i).l = c * atEnd (fun x => exp (a0 * x + b0)) (D i).l + (a1 - a0) * atEnd (fun x => x * exp (a0 * x + b0)) (D i).l := by
      generalize (D i).l = l
      induction l with
      | bot => simp
      | top => simp
      | coe l => simp only [atEnd_coe]; ring
    simp only [← hc, e] at k
    have := mul_lt_mul_of_pos_left k (hn i)
    linarith
  rw [eq a1 b1 h1, eq a0 b0 h0]
  refine (Finset.sum_lt_sum_of_nonempty ⟨hk.choose, Finset.mem_univ _⟩ fun i _ => row i).trans_le (le_of_eq ?_)
  have k : ∑ i, (failed (D i) * (log a1 + (a1 * p i + b1)) - (D i).n * (c * (exp (a0 * p i + b0) - atEnd (fun x => exp (a0 * x + b0)) (D i).l) +
        (a1 - a0) * (p i * exp (a0 * p i + b0) - atEnd (fun x => x * exp (a0 * x + b0)) (D i).l))) =
      ∑ i, (failed (D i) * (log a0 + (a0 * p i + b0)) - (D i).n * (exp (a0 * p i + b0) - atEnd (fun x => exp (a0 * x + b0)) (D i).l)) +
        (c - 1) * ∑ i, (failed (D i) - (D i).n * (exp (a0 * p i + b0) - atEnd (fun x => exp (a0 * x + b0)) (D i).l)) +
        (a1 - a0) * ∑ i, (failed (D i) * (1 / a0 + p i) - (D i).n * (p i * exp (a0 * p i + b0) - atEnd (fun x => x * exp (a0 * x + b0)) (D i).l)) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hc]; field_simp; ring
  rw [k, db, da, mul_zero, mul_zero, add_zero, add_zero]

/-! ## The mirror image -/

/-- Every row is a failure at a known time, which may be at the end of its window, or a unit found failed; no window has a lower limit, and each has an upper one. -/
def Early (D : ι → LineRow) : Prop :=
  ∀ i, ∃ q r : ℝ, q ≤ r ∧ 0 < (D i).n ∧ (D i).l = ⊥ ∧ (D i).r = r ∧ ((D i).seen = .at q ∨ ((D i).seen = .within ⊥ q ∧ q < r))

lemma Early.mirrored (h : Early D) : LateOr (mirror D) := fun i => by
  obtain ⟨q, r, hqr, hn, hl, hr, hs⟩ := h i
  refine ⟨-r, -q, by linarith, hn, by simp [mirror, LineRow.flip, hr], by simp [mirror, LineRow.flip, hl], ?_⟩
  rcases hs with e | ⟨e, hlt⟩
  · left; simp [mirror, LineRow.flip, e]
  · right; exact ⟨by simp [mirror, LineRow.flip, e], by linarith⟩

lemma early_data (h : Early D) (hk : SomeKnown D) : Data D where
  legal i := by
    obtain ⟨q, r, hqr, hn, hl, hr, hs⟩ := h i
    refine ⟨hn, ?_⟩
    rcases hs with e | ⟨e, hlt⟩ <;> rw [e, hl, hr]
    · exact ⟨EReal.bot_lt_coe q, EReal.coe_le_coe_iff.mpr hqr⟩
    · exact ⟨le_rfl, EReal.bot_lt_coe q, (EReal.coe_lt_coe_iff.mpr hlt).le⟩
  speaks i := by
    obtain ⟨q, r, hqr, hn, hl, hr, hs⟩ := h i
    rw [LineRow.Says]
    rcases hs with e | ⟨e, hlt⟩ <;> rw [e]
    · trivial
    · exact Or.inr (by rw [hr]; exact EReal.coe_lt_coe_iff.mpr hlt)
  nonempty := ⟨hk.choose⟩

/-- The time watched before the units were found or failed: of a unit from its last age `q` to the end of its window. -/
noncomputable def ahead (row : LineRow) : ℝ := row.n * (row.r.toReal - row.stops.toReal)

/-- The mean of the failures, and the middle of that time. -/
noncomputable def failMeanBack (D : ι → LineRow) : ℝ := (∑ i, failed (D i) * (D i).stops.toReal) / ∑ i, failed (D i)
noncomputable def middleBack (D : ι → LineRow) : ℝ := (∑ i, (D i).n * ∫ v in (D i).stops.toReal..(D i).r.toReal, v) / ∑ i, ahead (D i)

lemma failed_flip (row : LineRow) : failed row.flip = failed row := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    have e : (LineRow.flip ⟨.at y, l, r, n⟩).seen = .at (-y) := by simp [LineRow.flip]
    rw [failed_at e, failed_at (row := ⟨.at y, l, r, n⟩) rfl]; rfl
  | within p q =>
    have e : (LineRow.flip ⟨.within p q, l, r, n⟩).seen = .within (-q) (-p) := by simp [LineRow.flip]
    rw [failed_within e, failed_within (row := ⟨.within p q, l, r, n⟩) rfl]

lemma back (D : ι → LineRow) : ∑ i, failed (mirror D i) = ∑ i, failed (D i) ∧ ∑ i, watched (mirror D i) = ∑ i, ahead (D i) ∧
    failMean (mirror D) = -failMeanBack D ∧ middle (mirror D) = -middleBack D := by
  have e1 : ∀ i, failed (mirror D i) = failed (D i) := fun i => failed_flip _
  have e2 : ∀ i, (mirror D i).starts.toReal = -(D i).stops.toReal := fun i => by rw [mirror, flip_starts, EReal.toReal_neg_eq]
  have e3 : ∀ i, (mirror D i).l.toReal = -(D i).r.toReal := fun i => by rw [mirror]; exact EReal.toReal_neg_eq
  have e4 : ∀ i, watched (mirror D i) = ahead (D i) := fun i => by rw [watched, e2, e3, ahead]; simp only [mirror, LineRow.flip]; ring
  refine ⟨Finset.sum_congr rfl fun i _ => e1 i, Finset.sum_congr rfl fun i _ => e4 i, ?_, ?_⟩
  · simp only [failMean, failMeanBack, e1, e2, mul_neg, Finset.sum_neg_distrib, neg_div]
  · simp only [middle, middleBack, e2, e3, e4]
    rw [← neg_div, ← Finset.sum_neg_distrib]
    congr 1; refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_id, integral_id]; simp only [mirror, LineRow.flip]; ring

/-- **Theorem 7, the mirror image**, for the Normal and the LogNormal (on its log). There is a highest point exactly if the mean of the failures is before the middle of the time from
the last ages to the ends of the windows, and no single time explains every row. -/
theorem early_best_iff (h : Early D) (hk : SomeKnown D) : normal.HasBest D ↔ failMeanBack D < middleBack D ∧ ¬∃ t : ℝ, Explains D t := by
  have hD := early_data h hk
  have hM := h.mirrored
  have hk' : SomeKnown (mirror D) := by obtain ⟨i, y, e⟩ := hk; exact ⟨i, -y, by simp [mirror, LineRow.flip, e]⟩
  have hf := failed_pos hM hk'
  obtain ⟨b1, b2, b3, b4⟩ := back D
  by_cases ht : ∃ t : ℝ, Explains D t
  · obtain ⟨t, ht'⟩ := ht
    exact ⟨fun hb => absurd hb (families_no_best_of_one_time .normal hD ht' (Or.inr hk)), fun hc => absurd ⟨t, ht'⟩ hc.2⟩
  -- some time was watched, or a late time would explain every row
  have hw : 0 < ∑ i, watched (mirror D i) := by
    by_contra hc
    have z : ∀ i, watched (mirror D i) = 0 := fun i =>
      (Finset.sum_eq_zero_iff_of_nonneg fun i _ => hM.watched_nonneg i).mp (le_antisymm (not_lt.mp hc) (Finset.sum_nonneg fun i _ => hM.watched_nonneg i)) i (Finset.mem_univ i)
    refine ht ⟨∑ i, |(D i).r.toReal|, explains_iff.mpr fun i => ?_⟩
    obtain ⟨q, r, hqr, hn, hl, hr, hs⟩ := h i
    have hq : (D i).stops = q := by rcases hs with e | ⟨e, -⟩ <;> simp [LineRow.stops, e]
    have hs' : (D i).starts ≤ q := by rcases hs with e | ⟨e, -⟩ <;> simp [LineRow.starts, e]
    have zi := z i
    have eq : q = r := by
      have e2 : (mirror D i).starts.toReal = -q := by rw [mirror, flip_starts, EReal.toReal_neg_eq, hq, EReal.toReal_coe]
      have e3 : (mirror D i).l.toReal = -r := by show (-(D i).r).toReal = -r; rw [EReal.toReal_neg_eq, hr, EReal.toReal_coe]
      rw [watched, e2, e3] at zi
      rcases mul_eq_zero.mp zi with e | e
      · exact absurd e hn.ne'
      · linarith
    refine ⟨fun _ => hs'.trans (EReal.coe_le_coe_iff.mpr ?_), fun hlt => absurd hlt (by rw [hq, hr, eq]; exact lt_irrefl _)⟩
    calc q ≤ |(D i).r.toReal| := by rw [hr, EReal.toReal_coe, eq]; exact le_abs_self r
      _ ≤ _ := Finset.single_le_sum (f := fun i => |(D i).r.toReal|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
  have hs0 : (∃ i, ∃ y : ℝ, (D i).seen = .at y) := hk
  obtain ⟨i, y, e⟩ := hk
  have hl0 : (D i).l = ⊥ := by obtain ⟨q, r, -, -, hl, -⟩ := h i; exact hl
  have hN : NoTime D := by
    refine Or.inl (not_le.mp fun hc => ht ?_)
    -- the latest start inside is a time
    have s : (y : EReal) ≤ lastStart D := by
      refine le_trans (le_of_eq ?_) (le_iSup (fun i => insideStart (D i)) i)
      simp [insideStart, LineRow.starts, e, hl0]
    have u : lastStart D < ⊤ := by
      have : Nonempty ι := ⟨i⟩
      obtain ⟨j, hj⟩ := exists_eq_ciSup_of_finite (f := fun i => insideStart (D i))
      rw [lastStart, ← hj]
      obtain ⟨q, r, -, -, -, -, hs⟩ := h j
      rcases hs with e | ⟨e, -⟩ <;> · simp only [insideStart, LineRow.starts, e]; split_ifs <;> simp [EReal.coe_lt_top]
    have u' := (EReal.bot_lt_coe y).trans_le s
    exact ⟨(lastStart D).toReal, (EReal.coe_toReal u.ne u'.ne').ge, by rw [EReal.coe_toReal u.ne u'.ne']; exact hc⟩
  have lev : LevAllowed .normal D := fun hc => by simp at hc
  have top : limitTop D = (bestConstant (mirror D) : ℝ) := by
    refine (IsLUB.sSup_eq ?_)
    have eq : limitValues D = {x : EReal | FallAllowed (mirror D) ∧ ∃ H : ℝ, 0 < H ∧ x = (fallValue (mirror D) H : ℝ)} := by
      refine Subset.antisymm ?_ fun x hx => Or.inr (Or.inr hx)
      rintro x ((⟨c, hc, -⟩ | ⟨hA, -⟩) | (⟨hA, -⟩ | hx))
      · exact absurd ⟨i, y, e⟩ hc.2.2
      · exact absurd hl0 (hA i y y (by simp [LineRow.starts, e]) (by simp [LineRow.stops, e])).1
      · have := hA i hl0
        rw [LineRow.starts, e] at this
        exact absurd this (EReal.coe_ne_bot _)
      · exact hx
    rw [eq]; exact top_late hM hf hw
  have flip : ∀ a b, normal.lik (mirror D) a (-b) = normal.lik D a b := fun a b => by
    have := lik_mirror (L := normal) (D := D) a b; rwa [normal_flip] at this
  refine (best_iff_limits .normal lev hD hN).trans ?_
  rw [top]
  have iff : middle (mirror D) < failMean (mirror D) ↔ failMeanBack D < middleBack D := by rw [b3, b4]; exact neg_lt_neg_iff
  rw [← iff]
  constructor
  · rintro ⟨a, b, ha, k⟩
    refine ⟨not_le.mp fun hm => ?_, ht⟩
    have := below_constant normal_bends hM hf hw hm ha (-b)
    rw [flip] at this
    change _ ≤ ((normal.lik D a b : ℝ) : EReal) at k
    exact absurd (EReal.coe_le_coe_iff.mp k) (not_le.mpr this)
  · rintro ⟨hm, -⟩
    obtain ⟨a, b, ha, k⟩ := above_constant (F := .normal) (Or.inl rfl) hM hf hw hm
    have e' := flip a (-b)
    rw [neg_neg] at e'
    exact ⟨a, -b, ha, EReal.coe_le_coe_iff.mpr (by show _ ≤ normal.lik D a (-b); rw [← e']; exact k.le)⟩

end Surpyval.TruncatedBestLate

#print axioms Surpyval.TruncatedBestLate.late_best_iff
#print axioms Surpyval.TruncatedBestLate.late_reaches_iff
#print axioms Surpyval.TruncatedBestLate.forward_flat_best
#print axioms Surpyval.TruncatedBestLate.early_best_iff
