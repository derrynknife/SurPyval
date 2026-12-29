import SurpyvalProofs.TruncatedEnough

/-!
# A best answer exists: Theorem 5 of truncated.rst and its corollaries

* `coercive`: under the four things all members that are not worse than a given number are in one closed box of
  the half-plane.
* `four_things`: then there is a highest point. `families_four_things` is **Theorem 5** for the seven families.
* `known_unwindowed_iff`, `known_from_start_iff`, `known_to_end_iff`: **Corollaries 1, 2 and 3**: there is a
  highest point exactly if no single time explains every row.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedFour

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedOneTime TruncatedLosses TruncatedEnough

variable {L : Law} {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- What Theorem 5 asks of the rows. -/
structure FourThings (D : ι → LineRow) : Prop where
  /-- some unit whose window has no lower limit was running at some age -/
  running : ∃ i, ∃ p : ℝ, (D i).l = ⊥ ∧ (D i).starts = p
  /-- some unit whose window has no upper limit had failed by some age -/
  failed : ∃ i, ∃ q : ℝ, (D i).r = ⊤ ∧ (D i).stops = q
  /-- some unit was running at one age and had failed by another, or failed at a known age, in a window without a limit on one side at least -/
  between : ∃ i, ∃ p q : ℝ, (D i).starts = p ∧ (D i).stops = q ∧ ((D i).l = ⊥ ∨ (D i).r = ⊤)
  /-- no single time explains every row -/
  apart : firstEnd D < lastStart D

lemma real_stop {row : LineRow} (h : row.Legal) (hr : row.stops < row.r) : ∃ q : ℝ, row.stops = q := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact ⟨y, rfl⟩
  | within p q =>
    have h1 : p < q := h.2.2.1
    have h2 : q < r := hr
    exact ⟨q.toReal, (EReal.coe_toReal (h2.trans_le le_top).ne (bot_le.trans_lt h1).ne').symm⟩

lemma real_start {row : LineRow} (h : row.Legal) (hl : row.l < row.starts) : ∃ p : ℝ, row.starts = p := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact ⟨y, rfl⟩
  | within p q =>
    have h1 : p < q := h.2.2.1
    have h2 : l < p := hl
    exact ⟨p.toReal, (EReal.coe_toReal (h1.trans_le le_top).ne (bot_le.trans_lt h2).ne').symm⟩

/-- The rows at which the fourth thing is seen. -/
lemma apart_rows (h : ∀ i, (D i).Legal) (h4 : firstEnd D < lastStart D) :
    ∃ i j, ∃ p q : ℝ, q < p ∧ (D i).starts = p ∧ (D i).l < p ∧ (D j).stops = q ∧ (q : EReal) < (D j).r := by
  classical
  obtain ⟨i, hi⟩ := lt_iSup_iff.mp h4
  obtain ⟨j, hj⟩ := iInf_lt_iff.mp hi
  have hi' : (D i).l < (D i).starts := by
    by_contra hc
    simp [insideStart, hc] at hj
  have hj' : (D j).stops < (D j).r := by
    by_contra hc
    simp [insideEnd, hc] at hj
  obtain ⟨p, hp⟩ := real_start (h i) hi'
  obtain ⟨q, hq⟩ := real_stop (h j) hj'
  simp only [insideStart, insideEnd, hi', hj', ite_true] at hj
  refine ⟨i, j, p, q, ?_, hp, hp ▸ hi', hq, hq ▸ hj'⟩
  rw [hp, hq] at hj; exact EReal.coe_lt_coe_iff.mp hj

/-- A steep member is a bad one. -/
lemma steep_bounded (hT : Tame L) (hO : EndsAllowed L D) (h : ∀ i, (D i).Legal) (h4 : firstEnd D < lastStart D) (M : ℝ) :
    ∃ A, ∀ a b, 0 < a → -M ≤ L.lik D a b → a ≤ A := by
  obtain ⟨i, j, p, q, hqp, hp, hlp, hq, hqr⟩ := apart_rows h h4
  -- a time after `q` that is in the window of `j`, and one before `p` in that of `i`, on their sides of the middle
  obtain ⟨u, hqu, hum, hur⟩ : ∃ u : ℝ, q < u ∧ u ≤ (p + q) / 2 ∧ (u : EReal) ≤ (D j).r := by
    obtain ⟨x, hx, hxr⟩ := EReal.lt_iff_exists_real_btwn.mp hqr
    refine ⟨min x ((p + q) / 2), lt_min (EReal.coe_lt_coe_iff.mp hx) (by linarith), min_le_right _ _, ?_⟩
    exact (EReal.coe_le_coe_iff.mpr (min_le_left _ _)).trans hxr.le
  obtain ⟨v, hvp, hvm, hvl⟩ : ∃ v : ℝ, v < p ∧ (p + q) / 2 ≤ v ∧ (D i).l ≤ (v : EReal) := by
    obtain ⟨x, hx, hxr⟩ := EReal.lt_iff_exists_real_btwn.mp hlp
    refine ⟨max x ((p + q) / 2), max_lt (EReal.coe_lt_coe_iff.mp hxr) (by linarith), le_max_right _ _, ?_⟩
    exact hx.le.trans (EReal.coe_le_coe_iff.mpr (le_max_left _ _))
  obtain ⟨X1, h1⟩ := left_side hT hO h hq (sub_pos.mpr hqu) M
  obtain ⟨X2, h2⟩ := right_side hT hO h hp (sub_pos.mpr hvp) M
  refine ⟨max (X1 / (u - q)) (X2 / (p - v)), fun a b ha hM => ?_⟩
  rcases le_total (a * ((p + q) / 2) + b) 0 with hs | hs
  · have := h1 a b u ha (by linarith) hur (by nlinarith) hM
    exact ((le_div_iff₀ (sub_pos.mpr hqu)).mpr this).trans (le_max_left _ _)
  · have := h2 a b v ha (by linarith) hvl (by nlinarith) hM
    exact ((le_div_iff₀ (sub_pos.mpr hvp)).mpr this).trans (le_max_right _ _)

/-- A failure that is far after the top of the law, or a unit that ran past it, is a bad sign for `b` large; and the mirror image. -/
lemma place_bounded (hT : Tame L) (hO : EndsAllowed L D) (h : ∀ i, (D i).Legal) (h1 : ∃ i, ∃ p : ℝ, (D i).l = ⊥ ∧ (D i).starts = p)
    (h2 : ∃ i, ∃ q : ℝ, (D i).r = ⊤ ∧ (D i).stops = q) (A M : ℝ) :
    ∃ R, ∀ a b, 0 < a → a ≤ A → -M ≤ L.lik D a b → |b| ≤ R := by
  obtain ⟨i, p, hl, hp⟩ := h1
  obtain ⟨j, q, hr, hq⟩ := h2
  obtain ⟨X1, k1⟩ := left_side hT hO h hq one_pos M
  obtain ⟨X2, k2⟩ := right_side hT hO h hp one_pos M
  refine ⟨|X1| + |X2| + A * (|p| + |q| + 1), fun a b ha haA hM => abs_le.mpr ⟨?_, ?_⟩⟩
  · -- `b` is not far below
    have g0 := abs_nonneg X2; have g1 := le_abs_self X1; have g2 := abs_nonneg p; have g3 := le_abs_self q
    rcases le_total (q + 1) (-b / a) with hm | hm
    · have := k1 a b (-b / a) ha hm (by rw [hr]; exact le_top) (by field_simp; linarith) hM
      have e : a * (-b / a - q) = -b - a * q := by field_simp
      rw [e] at this
      nlinarith [mul_le_mul_of_nonneg_left g3 ha.le, mul_le_mul_of_nonneg_right haA (abs_nonneg q), mul_nonneg (ha.le.trans haA) g2]
    · rw [div_le_iff₀ ha] at hm
      have := abs_nonneg X1
      nlinarith [mul_le_mul_of_nonneg_left g3 ha.le, mul_le_mul_of_nonneg_right haA (abs_nonneg q), mul_nonneg (ha.le.trans haA) g2]
  · have g0 := abs_nonneg X1; have g1 := le_abs_self X2; have g2 := abs_nonneg q; have g3 := neg_abs_le p
    rcases le_total (-b / a) (p - 1) with hm | hm
    · have := k2 a b (-b / a) ha (by linarith) (by rw [hl]; exact bot_le) (by field_simp; linarith) hM
      have e : a * (p - -b / a) = b + a * p := by field_simp; ring
      rw [e] at this
      nlinarith [mul_le_mul_of_nonneg_left g3 ha.le, mul_le_mul_of_nonneg_right haA (abs_nonneg p), mul_nonneg (ha.le.trans haA) g2]
    · rw [le_div_iff₀ ha] at hm
      have := abs_nonneg X2
      nlinarith [mul_le_mul_of_nonneg_left g3 ha.le, mul_le_mul_of_nonneg_right haA (abs_nonneg p), mul_nonneg (ha.le.trans haA) g2]

/-- The density of a member is at most `a` times that at the top. -/
lemma f_le_top (hT : Tame L) (z : ℝ) : L.f z ≤ L.f 0 := by
  rcases le_total 0 z with h | h
  · exact hT.falls (mem_Ici.mpr le_rfl) (mem_Ici.mpr h) h
  · exact hT.rises (mem_Iic.mpr h) (mem_Iic.mpr le_rfl) h

/-- With `a` and `b` bounded a flat member is a bad one. -/
lemma flat_bounded (hT : Tame L) (h : ∀ i, (D i).Legal)
    (h3 : ∃ i, ∃ p q : ℝ, (D i).starts = p ∧ (D i).stops = q ∧ ((D i).l = ⊥ ∨ (D i).r = ⊤)) {A R : ℝ} (hA : 0 < A) (hR : 0 ≤ R) (M : ℝ) :
    ∃ a0, 0 < a0 ∧ ∀ a b, 0 < a → a ≤ A → |b| ≤ R → -M ≤ L.lik D a b → a0 ≤ a := by
  classical
  obtain ⟨j, p, q, hp, hq, hw⟩ := h3
  obtain ⟨delta, hdelta, hroom⟩ := common_room h
  obtain ⟨C, hC, hgain⟩ := gain hT hdelta
  -- the known times are bounded, so `a y + b` is
  obtain ⟨Y, hY0, hY⟩ := known_far D 0
  set G := A * rev L (-(A * Y + R)) with hG
  have hG0 : 0 ≤ G := mul_nonneg hA.le (rev_pos _).le
  set v := log (C * (1 + A + G)) with hv
  have hv0 : 0 ≤ v := log_nonneg (one_le_mul_of_one_le_of_one_le hC (by linarith))
  -- the row `j` has a chance of at most `a` times a constant, and its window at least another
  have f0 := L.pos 0
  obtain ⟨w, hw0, hw⟩ : ∃ w, 0 < w ∧ ∀ a b, 0 < a → a ≤ A → |b| ≤ R → w ≤ L.chance a b (D j).l (D j).r := by
    have low : ∀ (e : EReal), e ≠ ⊥ → ∃ w, 0 < w ∧ ∀ a b, 0 < a → a ≤ A → |b| ≤ R → w ≤ L.upTo a b e := fun e he => by
      induction e with
      | bot => exact absurd rfl he
      | top => exact ⟨1, one_pos, fun _ _ _ _ _ => le_rfl⟩
      | coe x =>
        refine ⟨L.F (-(A * |x| + R)), L.F_pos _, fun a b ha haA hb => L.mono.monotone ?_⟩
        have := neg_abs_le x; have := (abs_le.mp hb).1
        nlinarith [mul_le_mul_of_nonneg_right haA (abs_nonneg x)]
    have high : ∀ (e : EReal), e ≠ ⊤ → ∃ w, 0 < w ∧ ∀ a b, 0 < a → a ≤ A → |b| ≤ R → w ≤ 1 - L.upTo a b e := fun e he => by
      induction e with
      | bot => exact ⟨1, one_pos, fun _ _ _ _ _ => by simp⟩
      | top => exact absurd rfl he
      | coe x =>
        refine ⟨1 - L.F (A * |x| + R), sub_pos.mpr (L.F_lt_one _), fun a b ha haA hb => ?_⟩
        rw [Law.upTo_coe]
        refine sub_le_sub_left (L.mono.monotone ?_) 1
        have := le_abs_self x; have := (abs_le.mp hb).2
        nlinarith [mul_le_mul_of_nonneg_right haA (abs_nonneg x)]
    obtain ⟨o1, o2, o3, -⟩ := legal_order (h j)
    rcases hw with e | e
    · obtain ⟨w, w0, hw⟩ := low (D j).r (by
        intro hc; rw [hc, hq] at o3; exact absurd o3 (by simp))
      exact ⟨w, w0, fun a b ha haA hb => by rw [Law.chance, e]; simpa using hw a b ha haA hb⟩
    · obtain ⟨w, w0, hw⟩ := high (D j).l (by
        intro hc; rw [hc, hp] at o1; exact absurd o1 (by simp))
      exact ⟨w, w0, fun a b ha haA hb => by rw [Law.chance, e]; exact hw a b ha haA hb⟩
  obtain ⟨T, hT0, hTj⟩ : ∃ T, 0 < T ∧ ∀ a b, 0 < a → L.seen a b (D j).seen ≤ T * a := by
    refine ⟨L.f 0 * (1 + |q - p|), by positivity, fun a b ha => ?_⟩
    have hl := h j
    revert hl hp hq
    generalize D j = row
    obtain ⟨seen, l, r, n⟩ := row
    intro hp hq hl
    cases seen with
    | «at» y =>
      simp only [Law.seen, Law.dens]
      nlinarith [mul_le_mul_of_nonneg_left (f_le_top hT (a * y + b)) ha.le, mul_nonneg (mul_nonneg f0.le (abs_nonneg (q - p))) ha.le]
    | within p' q' =>
      obtain rfl : p' = p := hp
      obtain rfl : q' = q := hq
      have hpq : p < q := EReal.coe_lt_coe_iff.mp hl.2.2.1
      have hz : a * p + b < a * q + b := by nlinarith
      obtain ⟨c, -, e⟩ := exists_hasDerivAt_eq_slope L.F L.f hz L.cont_F.continuousOn fun x _ => L.deriv x
      have h5 := f_le_top hT c
      rw [e, show a * q + b - (a * p + b) = a * (q - p) by ring, div_le_iff₀ (mul_pos ha (sub_pos.mpr hpq))] at h5
      simp only [Law.seen, Law.chance, Law.upTo_coe]
      rw [abs_of_pos (sub_pos.mpr hpq)]
      nlinarith [mul_pos f0 ha]
  have hn := (h j).1
  set N := ∑ i, (D i).n with hN
  refine ⟨exp (-(M + N * v) / (D j).n) * (w / T), by positivity, fun a b ha haA hb hM => ?_⟩
  have hall : ∀ i, L.add a b (D i) ≤ (D i).n * v := fun i => by
    refine (hgain (D i) a b G (h i) (hroom i) ha hG0 fun y e _ _ => ?_).trans (mul_le_mul_of_nonneg_left (log_le_log (by positivity) (by gcongr)) (h i).1.le)
    have h6 : -(A * Y + R) ≤ a * y + b := by
      have := hY i y e; have := (abs_le.mp hb).1
      nlinarith [mul_le_mul_of_nonneg_right haA hY0, mul_le_mul_of_nonneg_left this ha.le]
    have := hT.rev_anti h6
    have := (rev_pos (L := L) (a * y + b)).le
    rw [hG]; gcongr
  have hsj : 0 < L.seen a b (D j).seen := by
    have hl := h j
    cases e : (D j).seen with
    | «at» y => exact L.dens_pos ha b y
    | within p' q' => exact L.chance_pos ha b ((legal_order hl).2.2.2 p' q' e)
  have hj : L.add a b (D j) ≤ (D j).n * log (T * a / w) := by
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    rw [log_div (by positivity) hw0.ne']
    exact sub_le_sub (log_le_log hsj (hTj a b ha)) (log_le_log hw0 (hw a b ha haA hb))
  have hsum : L.lik D a b ≤ (D j).n * log (T * a / w) + N * v := by
    have e1 : L.lik D a b = L.add a b (D j) + ∑ i ∈ Finset.univ.erase j, L.add a b (D i) := (Finset.add_sum_erase _ _ (Finset.mem_univ j)).symm
    have e2 : ∑ i ∈ Finset.univ.erase j, L.add a b (D i) ≤ ∑ i ∈ Finset.univ.erase j, (D i).n * v := Finset.sum_le_sum fun i _ => hall i
    have e3 : ∑ i, (D i).n * v = (D j).n * v + ∑ i ∈ Finset.univ.erase j, (D i).n * v := (Finset.add_sum_erase _ _ (Finset.mem_univ j)).symm
    rw [e1, hN, Finset.sum_mul, e3]
    have := mul_nonneg hn.le hv0
    linarith
  have h7 : -(M + N * v) / (D j).n ≤ log (T * a / w) := by rw [div_le_iff₀ hn]; linarith
  have h8 := (le_log_iff_exp_le (by positivity)).mp h7
  calc exp (-(M + N * v) / (D j).n) * (w / T) ≤ T * a / w * (w / T) := by gcongr
    _ = a := by field_simp

/-- **All members that are not worse than a given number are in one closed box.** -/
theorem coercive (hT : Tame L) (hO : EndsAllowed L D) (h : ∀ i, (D i).Legal) (h4 : FourThings D) (M : ℝ) :
    ∃ a0 A R, 0 < a0 ∧ ∀ a b, 0 < a → -M ≤ L.lik D a b → a0 ≤ a ∧ a ≤ A ∧ |b| ≤ R := by
  obtain ⟨A, hA⟩ := steep_bounded hT hO h h4.apart M
  obtain ⟨R, hR⟩ := place_bounded hT hO h h4.running h4.failed (max A 1) M
  obtain ⟨a0, ha0, hf⟩ := flat_bounded hT h h4.between (A := max A 1) (R := max R 0) (by positivity) (le_max_right _ _) M
  refine ⟨a0, max A 1, max R 0, ha0, fun a b ha hM => ?_⟩
  have h1 : a ≤ max A 1 := (hA a b ha hM).trans (le_max_left _ _)
  have h2 : |b| ≤ max R 0 := (hR a b ha h1 hM).trans (le_max_left _ _)
  exact ⟨hf a b ha h1 h2 hM, h1, h2⟩

/-- The log-likelihood is continuous on the half-plane. -/
lemma continuousOn_lik (L : Law) (h : ∀ i, (D i).Legal) : ContinuousOn (fun p : ℝ × ℝ => L.lik D p.1 p.2) {p | 0 < p.1} := by
  have cu : ∀ e : EReal, Continuous fun p : ℝ × ℝ => L.upTo p.1 p.2 e := fun e => by
    induction e with
    | bot => exact continuous_const
    | top => exact continuous_const
    | coe x => exact L.cont_F.comp (by fun_prop)
  refine continuousOn_finsetSum _ fun i _ => ?_
  have hl := h i
  obtain ⟨o1, o2, o3, o4⟩ := legal_order hl
  have hw : (D i).l < (D i).r := by
    revert hl
    generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    intro hl
    cases seen with
    | «at» y => exact hl.2.1.trans_le hl.2.2
    | within p q => exact (hl.2.1.trans_lt hl.2.2.1).trans_le hl.2.2.2
  refine continuousOn_const.mul (ContinuousOn.sub ?_ ?_)
  · cases e : (D i).seen with
    | «at» y =>
      refine ContinuousOn.log ?_ fun p hp => (L.dens_pos hp _ _).ne'
      exact (continuous_fst.mul (L.cont.comp (by fun_prop))).continuousOn
    | within p q => exact ((cu q).sub (cu p)).continuousOn.log fun x hx => (L.chance_pos hx _ (o4 p q e)).ne'
  · exact ((cu _).sub (cu _)).continuousOn.log fun x hx => (L.chance_pos hx _ hw).ne'

/-- **Theorem 5**, for every law that is `Tame`. -/
theorem four_things (hT : Tame L) (hO : EndsAllowed L D) (h : ∀ i, (D i).Legal) (h4 : FourThings D) : L.HasBest D := by
  obtain ⟨a0, A, R, ha0, hbox⟩ := coercive hT hO h h4 (-L.lik D 1 0)
  have m1 := hbox 1 0 one_pos (by simp)
  have hK : IsCompact (Icc a0 A ×ˢ Icc (-R) R) := isCompact_Icc.prod isCompact_Icc
  obtain ⟨⟨a, b⟩, hab, hmax⟩ := hK.exists_isMaxOn ⟨(1, 0), ⟨m1.1, m1.2.1⟩, abs_le.mp m1.2.2⟩
    ((continuousOn_lik L h).mono fun p hp => ha0.trans_le hp.1.1)
  have top := isMaxOn_iff.mp hmax
  refine ⟨a, b, ha0.trans_le hab.1.1, fun a' b' ha' => ?_⟩
  by_cases hc : L.lik D 1 0 ≤ L.lik D a' b'
  · have m := hbox a' b' ha' (by simpa using hc)
    exact top (a', b') ⟨⟨m.1, m.2.1⟩, abs_le.mp m.2.2⟩
  · exact (not_le.mp hc).le.trans (top (1, 0) ⟨⟨m1.1, m1.2.1⟩, abs_le.mp m1.2.2⟩)

/-- For the law of the largest value no failure at a known time is at the end of its own window. -/
def LevAllowed (F : Family) (D : ι → LineRow) : Prop := F = .largest → ∀ i y, (D i).seen = .at y → (y : EReal) < (D i).r

omit [Fintype ι] in
lemma LevAllowed.ends {F : Family} (h : LevAllowed F D) : EndsAllowed F.law D := by
  by_cases hF : F = .largest
  · exact Or.inr fun i y e => (h hF i y e).ne
  · exact Or.inl (F.ownEnd hF)

/-- **Theorem 5** for the page's laws. -/
theorem families_four_things (F : Family) (hF : LevAllowed F D) (h : ∀ i, (D i).Legal) (h4 : FourThings D) : F.law.HasBest D :=
  four_things F.tame hF.ends h h4

/-! ## The corollaries -/

lemma explains_of_not_apart (hD : Data D) (hk : SomeKnown D) (h : ¬ firstEnd D < lastStart D) : ∃ t : ℝ, Explains D t := by
  classical
  obtain ⟨i, y, e⟩ := hk
  have hl := hD.legal i
  have h1 : insideStart (D i) = y := by
    have : (D i).starts = y := by simp [LineRow.starts, e]
    have h2 : (D i).l < y := by
      revert hl e; generalize D i = row; obtain ⟨seen, l, r, n⟩ := row
      rintro e hl _; obtain rfl : seen = .at y := e; exact hl.2.1
    simp [insideStart, this, h2]
  have h3 : (y : EReal) ≤ lastStart D := h1 ▸ le_iSup (fun i => insideStart (D i)) i
  have h4 : lastStart D ≠ ⊤ := by
    have := hD.nonempty
    obtain ⟨j, hj⟩ := exists_eq_ciSup_of_finite (f := fun i => insideStart (D i))
    intro hc
    have h5 : insideStart (D j) = ⊤ := hj.trans hc
    by_cases hs : (D j).l < (D j).starts
    · obtain ⟨p, hp⟩ := real_start (hD.legal j) hs
      rw [insideStart, ite_eq_left hs, hp] at h5; exact absurd h5 (EReal.coe_ne_top p)
    · simp [insideStart, hs] at h5
  have h5 : lastStart D ≠ ⊥ := fun hc => by rw [hc] at h3; exact absurd h3 (by simp)
  refine ⟨(lastStart D).toReal, ?_, ?_⟩
  · rw [EReal.coe_toReal h4 h5]
  · rw [EReal.coe_toReal h4 h5]; exact not_lt.mp h

/-- With a failure at a known time and the first three things the fourth is exact. -/
lemma best_iff_of_three (F : Family) (hF : LevAllowed F D) (hD : Data D) (hk : SomeKnown D) (h1 : ∃ i, ∃ p : ℝ, (D i).l = ⊥ ∧ (D i).starts = p)
    (h2 : ∃ i, ∃ q : ℝ, (D i).r = ⊤ ∧ (D i).stops = q) (h3 : ∃ i, ∃ p q : ℝ, (D i).starts = p ∧ (D i).stops = q ∧ ((D i).l = ⊥ ∨ (D i).r = ⊤)) :
    F.law.HasBest D ↔ ¬ ∃ t : ℝ, Explains D t := by
  constructor
  · rintro hb ⟨t, ht⟩
    exact families_no_best_of_one_time F hD ht (Or.inr hk) hb
  · intro hn
    refine families_four_things F hF hD.legal ⟨h1, h2, h3, ?_⟩
    by_contra hc
    exact hn (explains_of_not_apart hD hk hc)

omit [Fintype ι] in
private lemma ends_of_known {i : ι} {y : ℝ} (e : (D i).seen = .at y) : (D i).starts = y ∧ (D i).stops = y := by
  simp [LineRow.starts, LineRow.stops, e]

/-- **Corollary 1.** Some unit without a window failed at a known time: there is a highest point exactly if no single time explains every row. -/
theorem known_unwindowed_iff (F : Family) (hF : LevAllowed F D) (hD : Data D) (h : ∃ i y, (D i).seen = .at y ∧ (D i).l = ⊥ ∧ (D i).r = ⊤) :
    F.law.HasBest D ↔ ¬ ∃ t : ℝ, Explains D t := by
  obtain ⟨i, y, e, hl, hr⟩ := h
  obtain ⟨e1, e2⟩ := ends_of_known e
  exact best_iff_of_three F hF hD ⟨i, y, e⟩ ⟨i, y, hl, e1⟩ ⟨i, y, hr, e2⟩ ⟨i, y, y, e1, e2, Or.inl hl⟩

/-- **Corollary 1, a failure between two times.** One of a unit without a window is enough too. -/
theorem between_unwindowed (F : Family) (hF : LevAllowed F D) (h : ∀ i, (D i).Legal)
    (h1 : ∃ i, ∃ p q : ℝ, (D i).seen = .within p q ∧ (D i).l = ⊥ ∧ (D i).r = ⊤) (h4 : firstEnd D < lastStart D) : F.law.HasBest D := by
  obtain ⟨i, p, q, e, hl, hr⟩ := h1
  have e1 : (D i).starts = p := by simp [LineRow.starts, e]
  have e2 : (D i).stops = q := by simp [LineRow.stops, e]
  exact families_four_things F hF h ⟨⟨i, p, hl, e1⟩, ⟨i, q, hr, e2⟩, ⟨i, p, q, e1, e2, Or.inl hl⟩, h4⟩

/-- **Corollary 2.** No unit has an upper limit, some failure is at a known time, and some unit watched from the start is more than found failed. -/
theorem known_from_start_iff (F : Family) (hD : Data D) (hr : ∀ i, (D i).r = ⊤) (hk : SomeKnown D) (h1 : ∃ i, ∃ p : ℝ, (D i).l = ⊥ ∧ (D i).starts = p) :
    F.law.HasBest D ↔ ¬ ∃ t : ℝ, Explains D t := by
  have hF : LevAllowed F D := fun _ i y _ => by rw [hr i]; exact EReal.coe_lt_top y
  obtain ⟨i, y, e⟩ := id hk
  obtain ⟨e1, e2⟩ := ends_of_known e
  exact best_iff_of_three F hF hD hk h1 ⟨i, y, hr i, e2⟩ ⟨i, y, y, e1, e2, Or.inr (hr i)⟩

/-- **Corollary 3.** No unit has a lower limit, some failure is at a known time, and some unit without an upper limit had failed by some age. -/
theorem known_to_end_iff (F : Family) (hF : LevAllowed F D) (hD : Data D) (hl : ∀ i, (D i).l = ⊥) (hk : SomeKnown D)
    (h2 : ∃ i, ∃ q : ℝ, (D i).r = ⊤ ∧ (D i).stops = q) : F.law.HasBest D ↔ ¬ ∃ t : ℝ, Explains D t := by
  obtain ⟨i, y, e⟩ := id hk
  obtain ⟨e1, e2⟩ := ends_of_known e
  exact best_iff_of_three F hF hD hk ⟨i, y, hl i, e1⟩ h2 ⟨i, y, y, e1, e2, Or.inl (hl i)⟩

end Surpyval.TruncatedFour

#print axioms Surpyval.TruncatedFour.coercive
#print axioms Surpyval.TruncatedFour.families_four_things
#print axioms Surpyval.TruncatedFour.known_unwindowed_iff
#print axioms Surpyval.TruncatedFour.between_unwindowed
#print axioms Surpyval.TruncatedFour.known_from_start_iff
#print axioms Surpyval.TruncatedFour.known_to_end_iff
