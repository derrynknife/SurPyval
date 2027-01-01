import SurpyvalProofs.MeasureOffsetWindowSquaresExamples
import SurpyvalProofs.MeasureOffsetWindowSquaresGrowth

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: an example without a best answer

For Theorem 48, part 3, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows"): a cover of cells that shows that there is no best answer.

* `example_none_seen`: two units, seen from the age 3/2 on, that failed at 2 and 3, with the chances 1 and `1 - 1 / e` and the weights 1 and 40. The best is at `λ = 0` and `s = 1`, which is no member: the sum
  falls as the shape goes to 0 and the offset to 1. The cover has four cells. Three are put by, and in the fourth, of a slow piece, `S` falls with `c` to `c = 1`, which is the end (fourth step); that
  face has no member in it.
* `late_ratio_falls`: with both starts at one age, `ρ` at the earlier age falls strictly as `λ` rises, from `λ = 0` on.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N_same N_closed share members)
open MeasureWindowSquares (gone gone_pos gone_zero gone_mono gone_nonneg gone_lt_one gone_continuous)
open MeasureWindowKappa

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The points -/

/-- Failures at 2 and 3, of units seen from 3/2 on. -/
noncomputable def lateAges : Fin 2 → ℝ := ![2, 3]
noncomputable def lateFrom : Fin 2 → WithBot ℝ := fun _ => ((3 / 2 : ℝ) : WithBot ℝ)
noncomputable def lateTo : Fin 2 → WithTop ℝ := fun _ => ⊤
noncomputable def lateWeights : Fin 2 → ℝ := ![1, 40]
noncomputable def lateChances : Fin 2 → ℝ := ![1, gone 1]

/-- Their places, with `E = 1` and `m = 3`. -/
noncomputable def latePlaces : Fin 2 → ℝ := ![1 / 2, 0]
noncomputable def lateStarts : Fin 2 → WithTop ℝ := fun _ => ((3 / 4 : ℝ) : WithTop ℝ)
noncomputable def lateEnds : Fin 2 → WithBot ℝ := fun _ => ⊥

lemma late_places : PlacesOf 1 3 lateAges lateFrom lateTo latePlaces lateStarts lateEnds := by
  refine ⟨?_, ?_, rfl⟩ <;> ext1 i
  · fin_cases i <;> norm_num [latePlaces, lateAges, share]
  · change ((3 / 4 : ℝ) : WithTop ℝ) = ((share 1 3 (3 / 2) : ℝ) : WithTop ℝ)
    congr 1; rw [share]; norm_num

lemma late_points : Seen 1 3 lateAges lateWeights lateChances lateFrom lateTo 1 where
  last i := by fin_cases i <;> norm_num [lateAges]
  finish _ _ e := absurd e WithTop.top_ne_coe
  known _ _ e := absurd e WithTop.top_ne_coe
  after i := by fin_cases i <;> exact WithBot.coe_lt_coe.mpr (by norm_num [lateAges])
  before _ := WithTop.coe_lt_top _
  pivot := by norm_num [lateAges]
  weight i := by fin_cases i <;> norm_num [lateWeights]
  chance i := by
    fin_cases i
    · exact ⟨zero_le_one, le_rfl⟩
    · exact ⟨gone_nonneg zero_le_one, (gone_lt_one 1).le⟩

lemma late_good {h l s : ℝ} (h0 : 0 ≤ h) (l0 : 0 ≤ l) (s0 : 0 ≤ s) (s1 : s ≤ 1) : (h, l, s) ∉ Zed lateStarts ∧ Good lateStarts (h, l, s) := by
  have : (h, l, s) ∉ Zed lateStarts := by
    rintro ⟨-, i, hi⟩
    have : 1 ≤ s * (3 / 4) := hi
    linarith
  exact ⟨this, ⟨h0, l0, s0, s1⟩, this⟩

/-! ## The one ratio -/

/-- `ρ` of the unit that failed at 2. -/
noncomputable def lateRatio (l s : ℝ) : ℝ := ratioTo 0 ((3 / 4 : ℝ) : WithTop ℝ) ((3 / 4 : ℝ) : WithTop ℝ) (1 / 2) l s

section Ratio

variable {h l s : ℝ}

lemma ways_up (s1 : s ≤ 1) : 0 < N 0 (1 / 2) s ∧ 0 < N (1 / 2) (3 / 4) s ∧ N 0 (1 / 2) s + N (1 / 2) (3 / 4) s = N 0 (3 / 4) s := by
  have a : s * 0 < 1 := by simp
  have b : s * (1 / 2) < 1 := by linarith
  have c : s * (3 / 4) < 1 := by linarith
  exact ⟨way_above (by norm_num) a b, way_above (by norm_num) b c, N_add a b c⟩

lemma late_ratio (s1 : s ≤ 1) : lateRatio l s = 1 - N 0 (1 / 2) s / N 0 (3 / 4) s * exp (kappa (l * N 0 (1 / 2) s) - kappa (l * N 0 (3 / 4) s)) := by
  obtain ⟨m0, d0, e⟩ := ways_up s1
  have b : s * (1 / 2) < 1 := by linarith
  have c : s * (3 / 4) < 1 := by linarith
  have p0 : 0 < N 0 (3 / 4) s := by linarith
  rw [lateRatio]
  rcases eq_or_ne l 0 with rfl | hl
  · rw [ratioTo, ite_eq_left rfl, wayFrom_coe, wayFrom_coe]
    simp only [zero_mul, sub_self, exp_zero, mul_one]
    rw [eq_sub_iff_add_eq, ← add_div, add_comm, e, div_self p0.ne']
  · rw [ratio_of_ne hl, hazardFrom_coe, hazardAt_in b, hazardAt_in c, exp_sub]
    have n : 1 - exp (-(l * N 0 (3 / 4) s)) ≠ 0 := by
      rw [← mul_exp_kappa]; exact mul_ne_zero (mul_ne_zero hl p0.ne') (exp_pos _).ne'
    have k1 := mul_exp_kappa (l * N 0 (1 / 2) s)
    have k2 := mul_exp_kappa (l * N 0 (3 / 4) s)
    have x2 := exp_pos (kappa (l * N 0 (3 / 4) s))
    rw [div_mul_div_comm, div_eq_iff n, sub_mul, one_mul]
    have : N 0 (1 / 2) s * exp (kappa (l * N 0 (1 / 2) s)) / (N 0 (3 / 4) s * exp (kappa (l * N 0 (3 / 4) s))) * (1 - exp (-(l * N 0 (3 / 4) s))) =
        1 - exp (-(l * N 0 (1 / 2) s)) := by
      rw [← k1, ← k2]; field_simp
    rw [this]; ring

/-- **`ρ` falls strictly as `λ` rises**, from `λ = 0` on. -/
theorem late_ratio_falls {r : ℝ} (s1 : s ≤ 1) (l0 : 0 ≤ l) (h : l < r) : lateRatio r s < lateRatio l s := by
  obtain ⟨m0, d0, e⟩ := ways_up s1
  have p0 : 0 < N 0 (3 / 4) s := by linarith
  rw [late_ratio s1, late_ratio s1]
  refine sub_lt_sub_left (mul_lt_mul_of_pos_left (exp_lt_exp.mpr ?_) (div_pos m0 p0)) 1
  have D : ∀ t, HasDerivAt (fun t => kappa (t * N 0 (1 / 2) s) - kappa (t * N 0 (3 / 4) s)) (N 0 (1 / 2) s * kappa1 (t * N 0 (1 / 2) s) - N 0 (3 / 4) s * kappa1 (t * N 0 (3 / 4) s)) t :=
    fun t => by
      have k : ∀ m : ℝ, HasDerivAt (fun t => kappa (t * m)) (m * kappa1 (t * m)) t := fun m =>
        (HasDerivAt.comp (h₂ := kappa) t (hasDerivAt_kappa (t * m)) ((hasDerivAt_id t).mul_const m)).congr_deriv (by ring)
      exact (k _).sub (k _)
  exact strictMonoOn_of_deriv_pos (convex_Ici 0) (fun t _ => (D t).continuousAt.continuousWithinAt) (fun t ht => by
    rw [interior_Ici] at ht
    rw [(D t).deriv, sub_pos]
    exact (by_way (le_of_lt ht)).1 (mem_Ici.mpr m0.le) (mem_Ici.mpr p0.le) (by linarith)) l0 (l0.trans h.le) h

/-- At `λ = 0` it is no more than 1/2, and 1/2 at `s = 1` alone. -/
lemma late_at_zero (s0 : 0 ≤ s) (s1 : s ≤ 1) : lateRatio 0 s ≤ 1 / 2 ∧ (s < 1 → lateRatio 0 s < 1 / 2) ∧ lateRatio 0 1 = 1 / 2 := by
  have F : ∀ {s : ℝ}, s ≤ 1 → lateRatio 0 s = 1 - N 0 (1 / 2) s / N 0 (3 / 4) s := fun h => by rw [late_ratio h]; simp
  have one : lateRatio 0 1 = 1 / 2 := by
    rw [F le_rfl, N_closed one_ne_zero (by norm_num) (by norm_num), N_closed one_ne_zero (by norm_num) (by norm_num)]
    have l2 := log_pos one_lt_two
    have : log 4 = 2 * log 2 := by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, log_pow]; norm_num
    norm_num [this]; field_simp; norm_num
  have lt : s < 1 → lateRatio 0 s < 1 / 2 := fun h => by
    obtain ⟨m0, d0, e⟩ := ways_up s1
    have p0 : 0 < N 0 (3 / 4) s := by linarith
    have key : N 0 (3 / 4) s < 2 * N 0 (1 / 2) s := by
      rcases s0.eq_or_lt with rfl | hs
      · have n : ∀ y : ℝ, N 0 y 0 = y := fun y => by rw [N]; simp
        rw [n, n]; norm_num
      · have b : 0 < 1 - s * (1 / 2) := by linarith
        have c : 0 < 1 - s * (3 / 4) := by linarith
        have g : log ((1 - s * (1 / 2)) ^ 2) < log (1 - s * (3 / 4)) := log_lt_log (by positivity) (by nlinarith)
        rw [log_pow] at g
        have n : ∀ y : ℝ, s * y < 1 → s * N 0 y s = -log (1 - s * y) := fun y hy => by
          rw [N_closed hs.ne' (by simp) hy, mul_zero, sub_zero, one_div, ← mul_assoc, mul_inv_cancel₀ hs.ne', one_mul, one_div, log_inv]
        refine lt_of_mul_lt_mul_left ?_ hs.le
        rw [mul_left_comm, n _ (by linarith), n _ (by linarith)]
        push_cast at g; linarith
    rw [F s1, sub_lt_comm, lt_div_iff₀ p0]; linarith
  refine ⟨?_, lt, one⟩
  rcases s1.eq_or_lt with rfl | h
  · exact one.le
  · exact (lt h).le

lemma late_below (l0 : 0 ≤ l) (s0 : 0 ≤ s) (s1 : s ≤ 1) (c : 0 < l ∨ s < 1) : lateRatio l s < 1 / 2 := by
  obtain ⟨a, b, -⟩ := late_at_zero s0 s1
  rcases l0.eq_or_lt with rfl | hl
  · exact b (c.resolve_left (lt_irrefl _))
  · exact (late_ratio_falls s1 le_rfl hl).trans_le a

lemma late_continuous : ContinuousOn (fun q : ℝ × ℝ => lateRatio q.1 q.2) {q | q.2 ≤ 1} := by
  refine ContinuousOn.congr (f := fun q : ℝ × ℝ => 1 - N 0 (1 / 2) q.2 / N 0 (3 / 4) q.2 * exp (kappa (q.1 * N 0 (1 / 2) q.2) - kappa (q.1 * N 0 (3 / 4) q.2))) ?_ fun q hq => late_ratio hq
  intro q hq
  have hq : q.2 ≤ 1 := hq
  obtain ⟨m0, d0, e⟩ := ways_up hq
  have n : ∀ y : ℝ, q.2 * y < 1 → ContinuousAt (fun q : ℝ × ℝ => N 0 y q.2) q := fun y hy =>
    ContinuousAt.comp (g := N 0 y) (f := Prod.snd) (N_smooth (by simp) hy).continuousAt continuousAt_snd
  have n1 := n (1 / 2) (by linarith)
  have n2 := n (3 / 4) (by linarith)
  have k : ∀ {f : ℝ × ℝ → ℝ}, ContinuousAt f q → ContinuousAt (fun q => kappa (f q)) q := fun h => kappa_smooth.continuous.continuousAt.comp h
  have p : N 0 (3 / 4) q.2 ≠ 0 := by linarith
  exact (continuousAt_const.sub ((n1.div n2 p).mul ((k (continuousAt_fst.mul n1)).sub (k (continuousAt_fst.mul n2))).rexp)).continuousWithinAt

/-- Where `λ ≥ 1/4` or `s ≤ 1/2` it is less than 1/2 by some number. -/
lemma late_number : ∃ r, 0 < r ∧ r < 1 / 2 ∧ ∀ l s, 0 ≤ l → 0 ≤ s → s ≤ 1 → 1 / 4 ≤ l ∨ s ≤ 1 / 2 → lateRatio l s ≤ r := by
  obtain ⟨g, g0, H⟩ := least_above (F := fun q : ℝ × ℝ => 1 / 2 - lateRatio q.1 q.2)
    ((isCompact_Icc.prod isCompact_Icc).union (isCompact_Icc.prod isCompact_Icc) : IsCompact (Icc (1 / 4 : ℝ) 2 ×ˢ Icc (0 : ℝ) 1 ∪ Icc (0 : ℝ) 2 ×ˢ Icc (0 : ℝ) (1 / 2)))
    (continuousOn_const.sub (late_continuous.mono (by rintro q (h | h); exacts [h.2.2, h.2.2.trans (by norm_num)]))) (by
      rintro q (h | h)
      · exact sub_pos.mpr (late_below (by linarith [h.1.1]) h.2.1 h.2.2 (Or.inl (by linarith [h.1.1])))
      · exact sub_pos.mpr (late_below h.1.1 h.2.1 (by linarith [h.2.2]) (Or.inr (by linarith [h.2.2]))))
  refine ⟨max (1 / 2 - g) (1 / 4), lt_max_of_lt_right (by norm_num), max_lt (by linarith) (by norm_num), fun l s l0 s0 s1 c => le_max_of_le_left ?_⟩
  have near : ∀ l, 0 ≤ l → l ≤ 2 → 1 / 4 ≤ l ∨ s ≤ 1 / 2 → lateRatio l s ≤ 1 / 2 - g := fun l l0 l2 c => by
    have := H (l, s) (by
      rcases c with c | c
      · exact Or.inl ⟨⟨c, l2⟩, s0, s1⟩
      · exact Or.inr ⟨⟨l0, l2⟩, s0, c⟩)
    simp only at this; linarith
  rcases le_or_gt l 2 with h | h
  · exact near l l0 h c
  · exact (late_ratio_falls s1 zero_le_two h).le.trans (near 2 zero_le_two le_rfl (Or.inl (by norm_num)))

end Ratio

/-! ## The sum -/

/-- The sum by `h` and `ρ`. -/
noncomputable def lateBy (h r : ℝ) : ℝ := exp (-(h * r)) ^ 2 + 40 * (gone h - gone 1) ^ 2

noncomputable def lateSum : ℝ × ℝ × ℝ → ℝ := sumAt latePlaces lateWeights lateChances lateStarts lateEnds 1

lemma lateSum_is {h l s : ℝ} (s1 : s ≤ 1) : lateSum (h, l, s) = lateBy h (lateRatio l s) := by
  obtain ⟨m0, d0, e⟩ := ways_up s1
  have p0 : 0 < N 0 (3 / 4) s := by linarith
  have piv : ratioTo 0 ((3 / 4 : ℝ) : WithTop ℝ) ((3 / 4 : ℝ) : WithTop ℝ) 0 l s = 1 := by
    rcases eq_or_ne l 0 with rfl | hl
    · rw [ratioTo, ite_eq_left rfl, wayFrom_coe, div_self p0.ne']
    · rw [ratio_of_ne hl, hazardAt_pivot (by simp), hazardFrom_coe, hazardAt_in (by linarith), div_self]
      rw [← mul_exp_kappa]; exact mul_ne_zero (mul_ne_zero hl p0.ne') (exp_pos _).ne'
  have a0 : seenChance (latePlaces 1) (lateStarts 1) (latePlaces 0) (lateStarts 0) (lateEnds 0) h l s = gone (h * lateRatio l s) :=
    chance_no_end (v := 0) (A := ((3 / 4 : ℝ) : WithTop ℝ)) (u := 1 / 2) (a := ((3 / 4 : ℝ) : WithTop ℝ)) (by linarith)
  have a1 : seenChance (latePlaces 1) (lateStarts 1) (latePlaces 1) (lateStarts 1) (lateEnds 1) h l s = gone h := by
    have := chance_no_end (v := 0) (A := ((3 / 4 : ℝ) : WithTop ℝ)) (u := 0) (a := ((3 / 4 : ℝ) : WithTop ℝ)) (h := h) (l := l) (s := s) (by simp)
    rw [piv, mul_one] at this; exact this
  rw [lateSum, sumAt, seenSquares, Fin.sum_univ_two]
  simp only
  rw [a0, a1, lateBy]
  change 1 * (gone (h * lateRatio l s) - 1) ^ 2 + 40 * (gone h - gone 1) ^ 2 = _
  rw [gone]; ring

lemma lateBy_falls {h r t : ℝ} (hh : 0 < h) (hr : r < t) : lateBy h t < lateBy h r := by
  have : exp (-(h * t)) < exp (-(h * r)) := exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left hr hh))
  have := pow_lt_pow_left₀ this (exp_pos _).le two_ne_zero
  rw [lateBy, lateBy]; linarith

/-- Outside `1/2 ≤ h ≤ 2` the pivot alone is above 1. -/
lemma late_pivot {h : ℝ} (r : ℝ) (hh : h < 1 / 2 ∨ 2 < h) : 1 ≤ lateBy h r := by
  have y1 : 36 / 100 < exp (-1) := by have := exp_neg_one_gt_d9; linarith
  have y2 : exp (-1) < 37 / 100 := by have := exp_neg_one_lt_d9; linarith
  have p := sq_nonneg (exp (-(h * r)))
  have key : 1 / 40 ≤ (gone h - gone 1) ^ 2 := by
    rcases hh with c | c
    · have g := gone_mono c.le
      have e : exp (-(1 / 2)) ^ 2 = exp (-1) := by rw [← exp_natCast_mul]; norm_num
      have x0 := exp_pos (-(1 / 2 : ℝ))
      have x1 : 6 / 10 < exp (-(1 / 2)) := by by_contra n; nlinarith
      have : 2 / 10 ≤ gone 1 - gone (1 / 2) := by rw [gone, gone]; linarith
      nlinarith
    · have g := gone_mono c.le
      have e : exp (-1) ^ 2 = exp (-2) := by rw [← exp_natCast_mul]; norm_num
      have : 2 / 10 ≤ gone 2 - gone 1 := by rw [gone, gone]; nlinarith
      nlinarith
  rw [lateBy]; linarith

/-! ## The cells -/

/-- The cell `1/2 ≤ h ≤ 2`, `c0 ≤ c ≤ c1`, `s0 ≤ s ≤ s1` of the fast piece, or of the slow one. -/
noncomputable def lateCell (κ : Kind) (c0 c1 s0 s1 : ℝ) : Cell := ⟨⟨κ, 0, 1⟩, ![1 / 2, c0, s0], ![((2 : ℝ) : WithTop ℝ), (c1 : WithTop ℝ), (s1 : WithTop ℝ)]⟩

section Cells

variable {κ : Kind} {c0 c1 s0 s1 : ℝ} {y : Fin 3 → ℝ}

lemma lateCell_has : (lateCell κ c0 c1 s0 s1).Has y ↔ (1 / 2 ≤ y 0 ∧ y 0 ≤ 2) ∧ (c0 ≤ y 1 ∧ y 1 ≤ c1) ∧ s0 ≤ y 2 ∧ y 2 ≤ s1 := by
  rw [Cell.Has, Fin.forall_fin_succ, Fin.forall_fin_succ, Fin.forall_fin_succ]
  simp only [IsEmpty.forall_iff, and_true]
  refine and_congr (and_congr Iff.rfl WithTop.coe_le_coe) (and_congr (and_congr Iff.rfl WithTop.coe_le_coe) (and_congr Iff.rfl WithTop.coe_le_coe))

lemma lateCell_point : (lateCell κ c0 c1 s0 s1).point y = (y 0, κ.rate (y 1) (y 2), y 2) := rfl

lemma late_fits (hκ : κ ≠ .passed) : (⟨κ, 0, 1⟩ : Piece).Fits latePlaces lateStarts 1 where
  low := le_rfl
  order := zero_le_one
  high := le_rfl
  starts _ := Or.inr ⟨3 / 4, rfl, by norm_num⟩
  ages i := by fin_cases i <;> norm_num [latePlaces]
  kind := ⟨fun h => absurd h hκ, fun h => by
    have : (1 : ℝ) ≤ 0 * (3 / 4) := h
    norm_num at this⟩

lemma lateCell_valid (hκ : κ ≠ .passed) (a1 : 0 ≤ c0) (a2 : 0 ≤ s0) (a3 : s1 ≤ 1) (slow : κ = .slow → c1 ≤ 1) : (lateCell κ c0 c1 s0 s1).Valid latePlaces lateStarts 1 where
  fits := late_fits hκ
  height := show (0 : ℝ) ≤ 1 / 2 by norm_num
  rate := a1
  rate_end := WithTop.coe_ne_top
  slow e := WithTop.coe_le_coe.mpr (slow e)
  low := a2
  high := WithTop.coe_le_coe.mpr a3

lemma lateCell_cut (t : ℝ) : ((lateCell κ c0 c1 s0 s1).below 1 t = lateCell κ c0 t s0 s1 ∧ (lateCell κ c0 c1 s0 s1).above 1 t = lateCell κ t c1 s0 s1) ∧
    (lateCell κ c0 c1 s0 s1).below 2 t = lateCell κ c0 c1 s0 t ∧ (lateCell κ c0 c1 s0 s1).above 2 t = lateCell κ c0 c1 t s1 := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> simp only [lateCell, Cell.below, Cell.above, Cell.mk.injEq, true_and, and_true] <;> ext1 j <;> fin_cases j <;> rfl

end Cells

/-! ## Theorem 48, part 3 -/

/-- **Theorem 48, part 3, by a cover of cells.** For every Weibull with an offset below 1 there is one with a lower sum: there is no best answer. -/
theorem example_none_seen : ∀ θ ∈ members 1, ∃ θ' ∈ members 1, windowSquares lateAges lateWeights lateChances lateFrom lateTo θ'.1 θ'.2.1 θ'.2.2 <
    windowSquares lateAges lateWeights lateChances lateFrom lateTo θ.1 θ.2.1 θ.2.2 := by
  obtain ⟨r, r0, r1, R⟩ := late_number
  -- the least of the sum with `ρ = r`, at the height `h₁`
  have cont : Continuous fun h => lateBy h r := by have := gone_continuous; unfold lateBy; fun_prop
  obtain ⟨h1, hh1, least⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr (by norm_num : (1 / 2 : ℝ) ≤ 2)) cont.continuousOn
  have least : ∀ h ∈ Icc (1 / 2 : ℝ) 2, lateBy h1 r ≤ lateBy h r := fun h hh => least hh
  have h10 : 0 < h1 := by linarith [hh1.1]
  set g := lateBy h1 r with hg
  have g1 : g ≤ 1 := by
    refine (least 1 ⟨by norm_num, by norm_num⟩).trans ?_
    rw [lateBy, sub_self, one_mul]
    have : exp (-r) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have := pow_le_one₀ (n := 2) (exp_pos _).le this
    linarith
  -- away from `λ = 0` near `s = 1` the sum is `g` or more
  have high : ∀ h ∈ Icc (1 / 2 : ℝ) 2, ∀ l s, 0 ≤ l → 0 ≤ s → s ≤ 1 → 1 / 4 ≤ l ∨ s ≤ 1 / 2 → g ≤ lateSum (h, l, s) := fun h hh l s l0 s0 s1 c => by
    rw [lateSum_is s1]
    refine (least h hh).trans ?_
    rcases (R l s l0 s0 s1 c).eq_or_lt with e | e
    · rw [e]
    · exact (lateBy_falls (by linarith [hh.1]) e).le
  have far : ∀ h l s : ℝ, s ≤ 1 → h < 1 / 2 ∨ 2 < h → g ≤ lateSum (h, l, s) := fun h l s s1 c => by rw [lateSum_is s1]; exact g1.trans (late_pivot _ c)
  set Put : Cell → Prop := fun K => (∃ y, K.Has y ∧ K.point y ∈ inside) → ∀ y, K.Has y → Good lateStarts (K.point y) → g ≤ lateSum (K.point y) with hPut
  have C : Covered latePlaces lateWeights lateChances lateStarts lateEnds 1 g 2 (1 / 2) ((2 : ℝ) : WithTop ℝ) ![lateCell .fast 0 2 0 1, lateCell .slow 0 1 0 1] Put := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · rintro ⟨h, l, s⟩ ⟨i1, i2, i3, i4⟩ c
      have i4 : s ≤ 1 := i4.le
      have H : h < 1 / 2 ∨ 2 < h → g ≤ lateSum (h, l, s) := far h l s i4
      rcases c with c | c | c
      · rcases lt_or_ge h (1 / 2) with a | a
        · exact H (Or.inl a)
        rcases lt_or_ge 2 h with b | b
        · exact H (Or.inr b)
        have c : 2 ≤ l := c
        exact high h ⟨a, b⟩ l s (by linarith) i3.le i4 (Or.inl (by linarith))
      · exact H (Or.inl c)
      · exact H (Or.inr (WithTop.coe_lt_coe.mp c))
    · intro j; fin_cases j
      · exact lateCell_valid (by decide) le_rfl le_rfl le_rfl fun e => absurd e (by decide)
      · exact lateCell_valid (by decide) le_rfl le_rfl le_rfl fun _ => le_rfl
    · rintro ⟨h, l, s⟩ ⟨_, i2, i3, i4⟩ a1 a2 a3
      have a1 : 1 / 2 ≤ h := a1
      have a2 : h ≤ 2 := WithTop.coe_le_coe.mp a2
      have a3 : l ≤ 2 := a3
      have i2 : 0 < l := i2
      have i3 : 0 < s := i3
      have i4 : s < 1 := i4
      rcases le_total s l with c | c
      · refine ⟨0, ![h, l - s, s], lateCell_has.mpr ⟨⟨a1, a2⟩, ⟨sub_nonneg.mpr c, show l - s ≤ 2 by linarith⟩, i3.le, i4.le⟩, ?_⟩
        change (h, l - s + s, s) = _
        rw [sub_add_cancel]
      · refine ⟨1, ![h, 1 - l / s, s], lateCell_has.mpr ⟨⟨a1, a2⟩, ⟨sub_nonneg.mpr ((div_le_one i3).mpr c), show 1 - l / s ≤ 1 by have := div_pos i2 i3; linarith⟩, i3.le, i4.le⟩, ?_⟩
        change (h, (1 - (1 - l / s)) * s, s) = _
        rw [sub_sub_cancel, div_mul_cancel₀ _ i3.ne']
    · intro j; fin_cases j
      · refine .putBy _ fun _ y hy _ => ?_
        obtain ⟨b0, b1, b2, b3⟩ := lateCell_has.mp hy
        refine high _ b0 (y 1 + y 2) _ (by linarith [b1.1]) b2 b3 ?_
        rcases le_total (y 2) (1 / 2) with c | c
        · exact Or.inr c
        · exact Or.inl (by linarith [b1.1])
      · refine .cut _ 1 (1 / 2) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (WithTop.coe_le_coe.mpr (show (1 / 2 : ℝ) ≤ 1 by norm_num)) ?_ ?_
        · refine ((lateCell_cut (1 / 2)).1.1).symm ▸ .putBy _ fun _ y hy _ => ?_
          obtain ⟨b0, b1, b2, b3⟩ := lateCell_has.mp hy
          refine high _ b0 ((1 - y 1) * y 2) _ (mul_nonneg (by linarith [b1.2]) b2) b2 b3 ?_
          rcases le_total (y 2) (1 / 2) with c | c
          · exact Or.inr c
          · exact Or.inl (by nlinarith [b1.2])
        refine ((lateCell_cut (1 / 2)).1.2).symm ▸ .cut _ 2 (1 / 2) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (WithTop.coe_le_coe.mpr (show (1 / 2 : ℝ) ≤ 1 by norm_num)) ?_ ?_
        · refine ((lateCell_cut (1 / 2)).2.1).symm ▸ .putBy _ fun _ y hy _ => ?_
          obtain ⟨b0, b1, b2, b3⟩ := lateCell_has.mp hy
          exact high _ b0 ((1 - y 1) * y 2) _ (mul_nonneg (by linarith [b1.2]) b2) b2 (by linarith) (Or.inr b3)
        refine ((lateCell_cut (1 / 2)).2.2).symm ▸ .falls _ 1 WithTop.coe_ne_top (fun y hy => ?_) (WithTop.coe_lt_coe.mpr (show (1 / 2 : ℝ) < 1 by norm_num)) (fun y hy t h ht => ?_)
          (fun n => absurd (Or.inr ⟨rfl, rfl, rfl⟩) n) fun _ => .putBy _ fun ⟨y, hy, n⟩ => ?_
        · obtain ⟨b0, b1, b2, b3⟩ := lateCell_has.mp hy
          exact (late_good (h := y 0) (l := (1 - y 1) * y 2) (s := y 2) (by linarith [b0.1]) (mul_nonneg (by linarith [b1.2]) (by linarith)) (by linarith) b3).1
        · obtain ⟨b0, b1, b2, b3⟩ := lateCell_has.mp hy
          have ht : t ≤ 1 := WithTop.coe_le_coe.mp ht
          rw [lateCell_point, lateCell_point, Function.update_self, Function.update_of_ne (by decide), Function.update_of_ne (by decide)]
          change lateSum (y 0, (1 - t) * y 2, y 2) < lateSum (y 0, (1 - y 1) * y 2, y 2)
          rw [lateSum_is b3, lateSum_is b3]
          exact lateBy_falls (by linarith [b0.1]) (late_ratio_falls b3 (mul_nonneg (by linarith) (by linarith)) (mul_lt_mul_of_pos_right (by linarith) (by linarith)))
        · -- at `c = 1` the law has `λ = 0`, and is no member
          exfalso
          have a : (1 : ℝ) ≤ y 1 := (hy 1).1
          have b : y 1 ≤ 1 := WithTop.coe_le_coe.mp (hy 1).2
          have l0 : 0 < (1 - y 1) * y 2 := n.2.1
          rw [show y 1 = 1 by linarith] at l0
          simp at l0
  refine window_none_by_cells late_points late_places C (f := lateBy h1 (1 / 2)) (lateBy_falls h10 r1) ⟨(h1, 0, 1), (late_good h10.le le_rfl zero_le_one le_rfl).2, ?_⟩ fun K hK => hK
  have := lateSum_is (h := h1) (l := 0) (s := 1) le_rfl
  rw [(late_at_zero zero_le_one le_rfl).2.2] at this
  exact this.le

end Surpyval.MeasureOffsetWindowSquares
