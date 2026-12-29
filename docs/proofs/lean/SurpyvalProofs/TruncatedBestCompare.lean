import SurpyvalProofs.TruncatedBestHazards

/-!
# Late entry for the Logistic, the LogLogistic and the GumbelLEV: Theorem 7c

`docs/proofs/truncated.rst`, Theorem 7c. With `D < 0` every member outside a closed and bounded set `Room`, which the data give, is below the best constant
hazard. So there is a highest point exactly if the highest value on that set is not below it (`compare_iff`).
-/

open Real Set Filter Topology MeasureTheory

set_option linter.unusedSectionVars false

namespace Surpyval.TruncatedBestCompare

open TruncatedDefinitions TruncatedRates TruncatedLosses TruncatedLimits TruncatedLimitsRight TruncatedLimitsWhole TruncatedLimitsReached TruncatedFour TruncatedLateRatio
  TruncatedBestNear TruncatedBestLate TruncatedBestHazards

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## Every member outside a set that the data give is below the best constant hazard -/

section
variable {L : Law} {k : ℝ}

/-- One row by its hazard. -/
lemma late_add {row : LineRow} {l p : ℝ} (hl : row.l = l) (hR : row.r = ⊤) (hs : row.seen = .at p ∨ row.seen = .within p ⊤) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    L.add a b row = failed row * (log a + log (haz L (a * p + b))) - row.n * rise L a b l p := by
  have S : ∀ z, 0 < 1 - L.F z := fun z => sub_pos.mpr (L.F_lt_one z)
  have w : L.chance a b l ⊤ = 1 - L.F (a * l + b) := by simp [Law.chance]
  unfold Law.add
  rw [hl, hR, w]
  rcases hs with e | e
  · have e1 : L.seen a b row.seen = a * haz L (a * p + b) * (1 - L.F (a * p + b)) := by rw [e]; simp only [Law.seen, Law.dens, haz]; field_simp [(S (a * p + b)).ne']
    rw [e1, log_mul (mul_pos ha (haz_pos _)).ne' (S _).ne', log_mul ha.ne' (haz_pos _).ne', failed_at e]; unfold rise; ring
  · have e1 : L.seen a b row.seen = 1 - L.F (a * p + b) := by rw [e]; simp [Law.seen, Law.chance]
    rw [e1, failed_within e]; unfold rise; ring

/-- The two sums of the page: `ℓ = d log a + ∑ n log r(y) - ∑ n (rise)`. -/
noncomputable def hazSum (L : Law) (D : ι → LineRow) (a b : ℝ) : ℝ := ∑ i, failed (D i) * log (haz L (a * (D i).starts.toReal + b))
noncomputable def riseSum (L : Law) (D : ι → LineRow) (a b : ℝ) : ℝ := ∑ i, (D i).n * rise L a b (D i).l.toReal (D i).starts.toReal

lemma late_starts {row : LineRow} {p : ℝ} (hs : row.seen = .at p ∨ row.seen = .within p ⊤) : row.starts = p := by rcases hs with e | e <;> simp [LineRow.starts, e]

lemma late_lik (h : Late D) {a : ℝ} (ha : 0 < a) (b : ℝ) : L.lik D a b = fails D * log a + hazSum L D a b - riseSum L D a b := by
  rw [Law.lik, fails, hazSum, riseSum, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
  rw [late_add hl hr hs ha, late_starts hs, hl, EReal.toReal_coe, EReal.toReal_coe]; ring

lemma failed_nonneg (h : Late D) (i : ι) : 0 ≤ failed (D i) := by
  obtain ⟨l, p, -, hn, -⟩ := h i
  unfold failed; split_ifs; exacts [hn.le, le_rfl]

lemma failed_le (h : Late D) (i : ι) : failed (D i) ≤ (D i).n := by
  obtain ⟨l, p, -, hn, -⟩ := h i
  unfold failed; split_ifs; exacts [le_rfl, hn.le]

lemma n_pos (h : Late D) (i : ι) : 0 < (D i).n := by obtain ⟨l, p, -, hn, -⟩ := h i; exact hn

variable (hR : Rises L k)
include hR

lemma rise_pos (hT : Tame L) {a b l p : ℝ} (ha : 0 < a) (hlp : l < p) : 0 < rise L a b l p :=
  (mul_pos (haz_pos _) (mul_pos ha (by linarith))).trans_le (rise_ge hT ha hlp.le)

lemma hazSum_le_zero (h : Late D) (a b : ℝ) : hazSum L D a b ≤ 0 :=
  Finset.sum_nonpos fun i _ => mul_nonpos_of_nonneg_of_nonpos (failed_nonneg h i) (log_nonpos (haz_pos _).le (hR.below_one _))

lemma riseSum_pos (hT : Tame L) (h : Late D) (hk : SomeKnown D) {a : ℝ} (ha : 0 < a) (b : ℝ) : 0 < riseSum L D a b := by
  refine Finset.sum_pos (fun i _ => ?_) ⟨hk.choose, Finset.mem_univ _⟩
  obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
  rw [late_starts hs, hl, EReal.toReal_coe, EReal.toReal_coe]; exact mul_pos hn (rise_pos hR hT ha hlp)

lemma log_haz_le (z : ℝ) : log (haz L z) ≤ z := by have := log_le_log (haz_pos z) (hR.below_exp z); rwa [log_exp] at this

/-- **Small `a`.** -/
lemma outside_small (hT : Tame L) (h : Late D) (hk : SomeKnown D) {a : ℝ} (ha : 0 < a) (hs : a ≤ rate D / exp 1) (b : ℝ) : L.lik D a b < bestConstant D := by
  have h3 := rate_pos h hk
  have k1 := log_le_log ha hs
  rw [log_div h3.ne' (exp_pos 1).ne', log_exp] at k1
  have k2 := mul_le_mul_of_nonneg_left k1 (fails_pos h hk).le
  have k3 := riseSum_pos hR hT h hk ha b
  have k4 := hazSum_le_zero hR h a b
  have e : rate D * time D = fails D := div_mul_cancel₀ _ (time_pos h hk).ne'
  rw [late_lik h ha, bestConstant_eq h hk, constant, e]; linarith

/-- **A late mode.** -/
lemma outside_late (hT : Tame L) (h : Late D) (hk : SomeKnown D) {a : ℝ} (ha : 0 < a) {b : ℝ} (hm : failMean D + 1 / rate D < -b / a) : L.lik D a b < bestConstant D := by
  have h1 := fails_pos h hk; have h3 := rate_pos h hk
  have e : rate D * time D = fails D := div_mul_cancel₀ _ (time_pos h hk).ne'
  have k1 : hazSum L D a b ≤ fails D * (a * failMean D + b) := by
    have e1 : fails D * (a * failMean D + b) = ∑ i, failed (D i) * (a * (D i).starts.toReal + b) := by
      have : fails D * failMean D = ∑ i, failed (D i) * (D i).starts.toReal := by rw [failMean]; exact mul_div_cancel₀ _ h1.ne'
      rw [show fails D * (a * failMean D + b) = a * (fails D * failMean D) + b * fails D by ring, this, fails, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [e1]; exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_haz_le hR _) (failed_nonneg h i)
  have k2 : a * failMean D + b < -(a / rate D) := by
    rw [lt_div_iff₀ ha] at hm
    have : (failMean D + 1 / rate D) * a = a * failMean D + a / rate D := by ring
    linarith
  have k3 := log_le_sub_one_of_pos (div_pos ha h3)
  rw [log_div ha.ne' h3.ne'] at k3
  have k4 := mul_lt_mul_of_pos_left (show log a + (a * failMean D + b) < log (rate D) - 1 by linarith) h1
  have k5 := riseSum_pos hR hT h hk ha b
  rw [late_lik h ha, bestConstant_eq h hk, constant, e]; linarith

/-- **Large `a`.** `y` is the earliest failure, with the weight `n₁`; the row `j` ends last, at `v`. -/
lemma outside_large (hT : Tame L) (h : Late D) (hk : SomeKnown D) {y v n1 kap : ℝ} {j : ι} (hy : n1 = ∑ i, if (D i).starts.toReal = y then failed (D i) else 0)
    (hv : (D j).starts.toReal = v) (hyv : y < v) (k0 : 0 < kap) (k1 : kap ≤ n1) (k2 : kap ≤ (D j).n / 2) {a : ℝ} (ha : 0 < a)
    (hl : 2 * fails D / (kap * (v - max (D j).l.toReal y)) * log (2 * time D / (kap * (v - max (D j).l.toReal y))) < a) (b : ℝ) : L.lik D a b < bestConstant D := by
  have h1 := fails_pos h hk; have h2 := time_pos h hk; have h3 := rate_pos h hk
  have e : rate D * time D = fails D := div_mul_cancel₀ _ h2.ne'
  obtain ⟨l, p, hlp, hn, hl', hr, hs⟩ := h j
  rw [late_starts hs, EReal.toReal_coe] at hv
  subst hv
  rw [hl', EReal.toReal_coe] at hl
  set del := p - max l y with hdel
  have d0 : 0 < del := sub_pos.mpr (max_lt hlp hyv)
  -- what the early failures and the late unit lose
  have q1 : hazSum L D a b ≤ n1 * min 0 (a * y + b) := by
    rw [hy, Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => ?_
    have z := log_nonpos (haz_pos (a * (D i).starts.toReal + b)).le (hR.below_one _)
    split_ifs with hc
    · rw [hc]; exact mul_le_mul_of_nonneg_left (le_min (hc ▸ z) (log_haz_le hR _)) (failed_nonneg h i)
    · rw [zero_mul]; exact mul_nonpos_of_nonneg_of_nonpos (failed_nonneg h i) z
  have q2 : (D j).n * rise L a b l p ≤ riseSum L D a b := by
    have := Finset.single_le_sum (f := fun i => (D i).n * rise L a b (D i).l.toReal (D i).starts.toReal) (fun i _ => by
      obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
      rw [late_starts hs, hl, EReal.toReal_coe, EReal.toReal_coe]; exact (mul_pos hn (rise_pos hR hT ha hlp)).le) (Finset.mem_univ j)
    simp only [late_starts hs, hl', EReal.toReal_coe] at this
    exact this
  have q3 : kap * del * a ≤ (D j).n * rise L a b l p - n1 * min 0 (a * y + b) := by
    set m := -b / a with hm
    have em : ∀ x, a * x + b = a * (x - m) := fun x => by rw [hm]; field_simp; ring
    -- the hazard is at least a half after the mode
    have q4 : a / 2 * (p - max l m) ≤ rise L a b l p := by
      by_cases hc : max l m ≤ p
      · have r1 := rise_ge hT (b := b) ha hc
        have r2 := hR.half (a * max l m + b) (by rw [em]; exact mul_nonneg ha.le (sub_nonneg.mpr (le_max_right _ _)))
        have r3 : rise L a b (max l m) p ≤ rise L a b l p := by
          have r4 := rise_ge hT (b := b) ha (le_max_left l m)
          have r5 : 0 ≤ rise L a b l (max l m) := le_trans (mul_nonneg (haz_pos _).le (mul_nonneg ha.le (sub_nonneg.mpr (le_max_left _ _)))) r4
          unfold rise at *; linarith
        have r6 : 0 ≤ a * (p - max l m) := mul_nonneg ha.le (sub_nonneg.mpr hc)
        nlinarith
      · exact le_trans (mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)) (rise_pos hR hT ha hlp).le
    have q5 : 0 ≤ rise L a b l p := (rise_pos hR hT ha hlp).le
    have q6 : min 0 (a * y + b) ≤ 0 := min_le_left _ _
    have q7 : min 0 (a * y + b) ≤ a * (y - m) := by rw [← em]; exact min_le_right _ _
    -- both together
    have q8 : del * a ≤ 2 * rise L a b l p + -min 0 (a * y + b) := by
      rcases le_total l m with hc | hc
      · rw [max_eq_right hc] at q4
        have : del ≤ p - y := by rw [hdel]; linarith [le_max_right l y]
        nlinarith
      · rw [max_eq_left hc] at q4
        have : del ≤ p - l := by rw [hdel]; linarith [le_max_left l y]
        nlinarith
    have q9 := mul_le_mul_of_nonneg_left q8 k0.le
    have q10 := mul_le_mul_of_nonneg_right k2 (by positivity : 0 ≤ 2 * rise L a b l p)
    have q11 := mul_le_mul_of_nonneg_right k1 (by linarith : 0 ≤ -min 0 (a * y + b))
    linarith
  -- a logarithm is below its tangent
  have c0 : 0 < kap * del := mul_pos k0 d0
  have k3 := log_le_sub_one_of_pos (show 0 < a / (2 * fails D / (kap * del)) by positivity)
  rw [log_div ha.ne' (by positivity)] at k3
  have k4 := mul_le_mul_of_nonneg_left k3 h1.le
  have e2 : fails D * (a / (2 * fails D / (kap * del)) - 1) = kap * del * a / 2 - fails D := by field_simp
  have e3 : log (2 * time D / (kap * del)) = log (2 * fails D / (kap * del)) - log (rate D) := by
    rw [← log_div (by positivity) h3.ne']; congr 1; rw [rate]; field_simp
  have k5 : fails D * log (2 * time D / (kap * del)) < kap * del * a / 2 := by
    have := mul_lt_mul_of_pos_left hl (show 0 < kap * del / 2 by positivity)
    have e4 : kap * del / 2 * (2 * fails D / (kap * del) * log (2 * time D / (kap * del))) = fails D * log (2 * time D / (kap * del)) := by field_simp
    linarith
  rw [e3] at k5
  rw [late_lik h ha, bestConstant_eq h hk, constant, e]; nlinarith

omit hR in
/-- `x - 1 - log x` at a distance `e` or more from 1. -/
lemma gap_far {x e : ℝ} (hx : 0 < x) (he : 0 < e) (he1 : e ≤ 1 / 4) (hd : e < |x - 1|) : e ^ 2 / 3 ≤ x - 1 - log x := by
  rcases lt_abs.mp hd with h | h
  · have k1 : log (1 + e) ≤ e - e ^ 2 / 3 := by
      rw [log_le_iff_le_exp (by linarith)]
      have := quadratic_le_exp_of_nonneg (show 0 ≤ e - e ^ 2 / 3 by nlinarith)
      nlinarith [sq_nonneg e, mul_pos he he, mul_pos (mul_pos he he) he, mul_nonneg (mul_pos he he).le (sub_nonneg.mpr he1)]
    have k2 := log_le_sub_one_of_pos (show 0 < x / (1 + e) by positivity)
    rw [log_div hx.ne' (by linarith)] at k2
    have k3 : x / (1 + e) - 1 ≤ x - (1 + e) := by rw [div_sub_one (by linarith), div_le_iff₀ (by linarith)]; nlinarith
    linarith
  · have p1 : 0 < 1 - e := by linarith
    have k1 : log (1 - e) ≤ -e - e ^ 2 / 3 := by
      rw [log_le_iff_le_exp p1]
      set s := e + e ^ 2 / 3 with hs
      have s0 : 0 ≤ s := by positivity
      have s1 : s ≤ 1 := by nlinarith
      have b := exp_bound' s0 s1 (n := 3) (by norm_num)
      norm_num [Finset.sum_range_succ, Nat.factorial] at b
      have e1 : exp (-e - e ^ 2 / 3) * exp s = 1 := by rw [← exp_add, hs]; simp
      have p2 := exp_pos s
      have key : (1 - e) * exp s ≤ 1 := by
        refine (mul_le_mul_of_nonneg_left b p1.le).trans ?_
        have a2 := mul_pos he he
        have a3 := mul_pos a2 he
        have a4 := mul_pos a3 he
        rw [hs]
        have b1 : e ^ 3 ≤ e ^ 2 / 4 := by nlinarith
        have b2 : e ^ 4 ≤ e ^ 3 / 4 := by nlinarith
        have b3 : 0 ≤ e ^ 5 := by positivity
        have b4 : 0 ≤ e ^ 6 := by positivity
        have b5 : 0 ≤ e ^ 7 := by positivity
        have b6 : e ^ 5 ≤ e ^ 4 / 4 := by nlinarith
        have b7 : e ^ 6 ≤ e ^ 5 / 4 := by nlinarith
        nlinarith
      by_contra hc
      push Not at hc
      nlinarith
    have k2 := log_le_sub_one_of_pos (show 0 < x / (1 - e) by positivity)
    rw [log_div hx.ne' p1.ne'] at k2
    have k3 : x / (1 - e) - 1 ≤ x - (1 - e) := by
      rw [div_sub_one p1.ne', div_le_iff₀ p1]; nlinarith
    nlinarith

omit hR in
/-- `x e^(-c x) ≤ 1 / (e c)`, and so the change of `e^(-a x)` with `a`. -/
lemma fade_change {a H x c : ℝ} (hx : 0 ≤ x) (hc : 0 < c) (h1 : c ≤ a) (_ : c ≤ H) (haH : a ≤ H) : 0 ≤ exp (-(a * x)) - exp (-(H * x)) ∧ exp (-(a * x)) - exp (-(H * x)) ≤ (H - a) / (exp 1 * c) := by
  constructor
  · exact sub_nonneg.mpr (exp_le_exp.mpr (by nlinarith))
  · have k1 := add_one_le_exp (-((H - a) * x))
    have e1 : exp (-(H * x)) = exp (-(a * x)) * exp (-((H - a) * x)) := by rw [← exp_add]; congr 1; ring
    have p := exp_pos (-(a * x))
    have k2 : exp (-(a * x)) - exp (-(H * x)) ≤ (H - a) * (x * exp (-(a * x))) := by rw [e1]; nlinarith
    have k3 : x * exp (-(a * x)) ≤ 1 / (exp 1 * c) := by
      rw [le_div_iff₀ (by positivity)]
      have k4 := add_one_le_exp (a * x - 1)
      have e2 : exp (a * x - 1) * exp 1 * exp (-(a * x)) = 1 := by rw [← exp_add, ← exp_add]; ring_nf; simp
      have k5 : c * x ≤ exp (a * x - 1) := by nlinarith
      have := mul_le_mul_of_nonneg_right k5 (by positivity : 0 ≤ exp 1 * exp (-(a * x)))
      nlinarith
    calc _ ≤ (H - a) * (x * exp (-(a * x))) := k2
      _ ≤ (H - a) * (1 / (exp 1 * c)) := mul_le_mul_of_nonneg_left k3 (by linarith)
      _ = _ := by ring

omit hR in
/-- `D(a)` changes by at most `N |a / H - 1|` near `H`. -/
lemma tilt_change (h : Late D) (h0 : ∀ i, 0 ≤ (D i).l) {a H : ℝ} (hH : 0 < H) (ha : |a / H - 1| ≤ 1 / 4) : tilt D a - tilt D H ≤ units D * |a / H - 1| := by
  obtain ⟨a1, a2⟩ := abs_le.mp ha
  have a3 : 3 / 4 * H ≤ a := by have : 3 / 4 ≤ a / H := by linarith
                                rwa [le_div_iff₀ hH] at this
  have c0 : 0 < 3 / 4 * H := by positivity
  rw [tilt, tilt, ← Finset.sum_sub_distrib, units, Finset.sum_mul]
  refine Finset.sum_le_sum fun i _ => ?_
  obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
  have l0 : 0 ≤ l := by have := h0 i; rw [hl] at this; exact EReal.coe_nonneg.mp this
  have f0 := failed_nonneg h i
  have f1 := failed_le h i
  -- `8 / (3 e) ≤ 1`
  have e0 : ∀ t : ℝ, 0 ≤ t → 2 * (t / (exp 1 * (3 / 4 * H))) ≤ t / H := fun t ht => by
    have := exp_one_gt_d9
    rw [div_eq_mul_one_div t H, ← mul_div_assoc, div_le_iff₀ (by positivity)]
    have : t * (1 / H) * (exp 1 * (3 / 4 * H)) = t * (exp 1 * (3 / 4)) := by field_simp
    rw [this]; nlinarith
  rw [tiltRow, tiltRow, late_starts hs, hl, EReal.toReal_coe, EReal.toReal_coe]
  have p0 : 0 ≤ p := l0.trans hlp.le
  rcases le_total a H with hc | hc
  · obtain ⟨u1, u2⟩ := fade_change (H := H) l0 c0 a3 (by linarith) hc
    obtain ⟨w1, w2⟩ := fade_change (H := H) p0 c0 a3 (by linarith) hc
    have e1 : |a / H - 1| = (H - a) / H := by rw [abs_of_nonpos (by rw [sub_nonpos, div_le_one hH]; exact hc)]; field_simp; ring
    have k := mul_le_mul_of_nonneg_left (e0 (H - a) (by linarith)) hn.le
    rw [e1]; nlinarith
  · obtain ⟨u1, u2⟩ := fade_change (a := H) (H := a) l0 c0 (by linarith) a3 hc
    obtain ⟨w1, w2⟩ := fade_change (a := H) (H := a) p0 c0 (by linarith) a3 hc
    have e1 : |a / H - 1| = (a - H) / H := by rw [abs_of_nonneg (by rw [sub_nonneg, one_le_div hH]; exact hc)]; field_simp
    have k := mul_le_mul_of_nonneg_left (e0 (a - H) (by linarith)) hn.le
    rw [e1]; nlinarith

omit hR in
lemma tilt_bounds (h : Late D) (h0 : ∀ i, 0 ≤ (D i).l) {a : ℝ} (ha : 0 < a) : -fails D ≤ tilt D a ∧ tilt D a ≤ units D ∧ fails D ≤ units D ∧
    ∑ i, failed (D i) * exp (-(a * (D i).starts.toReal)) ^ 2 ≤ fails D := by
  have key : ∀ i, 0 ≤ exp (-(a * (D i).l.toReal)) - exp (-(a * (D i).starts.toReal)) ∧ exp (-(a * (D i).l.toReal)) ≤ 1 ∧ exp (-(a * (D i).starts.toReal)) ≤ 1 := fun i => by
    obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
    have l0 : 0 ≤ l := by have := h0 i; rw [hl] at this; exact EReal.coe_nonneg.mp this
    rw [late_starts hs, hl, EReal.toReal_coe, EReal.toReal_coe]
    exact ⟨sub_nonneg.mpr (exp_le_exp.mpr (by nlinarith)), exp_le_one_iff.mpr (by nlinarith), exp_le_one_iff.mpr (by nlinarith)⟩
  refine ⟨?_, ?_, Finset.sum_le_sum fun i _ => failed_le h i, ?_⟩
  · rw [fails, ← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    obtain ⟨k1, k2, k3⟩ := key i
    have := failed_nonneg h i; have := n_pos h i
    unfold tiltRow; nlinarith [mul_nonneg this.le k1]
  · refine Finset.sum_le_sum fun i _ => ?_
    obtain ⟨k1, k2, k3⟩ := key i
    have := failed_nonneg h i; have := n_pos h i; have p1 := exp_pos (-(a * (D i).starts.toReal))
    unfold tiltRow; nlinarith [mul_nonneg (failed_nonneg h i) p1.le, mul_pos this p1]
  · refine Finset.sum_le_sum fun i _ => ?_
    obtain ⟨k1, k2, k3⟩ := key i
    have p1 := exp_pos (-(a * (D i).starts.toReal))
    have : exp (-(a * (D i).starts.toReal)) ^ 2 ≤ 1 := by nlinarith
    have := mul_le_mul_of_nonneg_left this (failed_nonneg h i); linarith

/-- **Next to the exponential laws**: `ℓ ≤ L(a) + ω D(a) + ω² d / 2`, `ω = k exp (-b)`. -/
lemma beside_constant (h : Late D) (h0 : ∀ i, 0 ≤ (D i).l) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    L.lik D a b ≤ constant D a + k * exp (-b) * tilt D a + (k * exp (-b)) ^ 2 * fails D / 2 := by
  set w := k * exp (-b) with hw
  have row : ∀ i, L.add a b (D i) ≤ failed (D i) * log a - a * watched (D i) + w * tiltRow a (D i) + w ^ 2 / 2 * (failed (D i) * exp (-(a * (D i).starts.toReal)) ^ 2) := fun i => by
    obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
    rw [late_add hl hr hs ha, tiltRow, watched, late_starts hs, hl, EReal.toReal_coe, EReal.toReal_coe]
    have k1 := mul_le_mul_of_nonneg_left (hR.past (b := b) ha hlp.le) hn.le
    have k2 := mul_le_mul_of_nonneg_left (hR.dens a b p) (failed_nonneg h i)
    rw [← hw] at k1 k2
    nlinarith
  refine (Finset.sum_le_sum fun i _ => row i).trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
  have := mul_le_mul_of_nonneg_left (tilt_bounds h h0 ha).2.2.2 (by positivity : 0 ≤ w ^ 2 / 2)
  simp only [constant, tilt, fails, time] at *; linarith

/-- The `ω₁` of the page. -/
noncomputable def least (D : ι → LineRow) : ℝ := fails D * tilt D (rate D) ^ 2 / (72 * units D ^ 3)

/-- **A mode far before the data.** -/
lemma outside_far (h : Late D) (hk : SomeKnown D) (h0 : ∀ i, 0 ≤ (D i).l) (hD : tilt D (rate D) < 0) {a : ℝ} (ha : 0 < a) {b : ℝ} (hb : k * exp (-b) < least D) :
    L.lik D a b < bestConstant D := by
  have h1 := fails_pos h hk; have h3 := rate_pos h hk
  obtain ⟨t1, -, t3, -⟩ := tilt_bounds h h0 h3
  obtain ⟨-, t2, -, -⟩ := tilt_bounds h h0 ha
  have w0 : 0 < k * exp (-b) := mul_pos hR.k_pos (exp_pos _)
  have key := beside_constant hR h h0 ha b
  unfold least at hb
  set w := k * exp (-b)
  set d := fails D
  set N := units D
  set T := tilt D (rate D)
  have N0 : 0 < N := h1.trans_le t3
  have up := constant_le h hk ha
  set e := -T / (4 * N) with he
  have e0 : 0 < e := div_pos (by linarith) (by positivity)
  have e1 : e ≤ 1 / 4 := by rw [he, div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
  have eN : T = -(4 * N * e) := by rw [he]; field_simp
  -- `ω₁ = 2 d e² / (9 N)`
  have w1 : w * N < 2 / 9 * d * e ^ 2 := by
    rw [eN, lt_div_iff₀ (by positivity)] at hb
    have : w * (72 * N ^ 3) = w * N * (72 * N ^ 2) := by ring
    have e2 : d * (-(4 * N * e)) ^ 2 = 2 / 9 * d * e ^ 2 * (72 * N ^ 2) := by ring
    rw [this, e2] at hb
    exact lt_of_mul_lt_mul_right hb (by positivity)
  have e3 : e ^ 2 ≤ 1 / 16 := by nlinarith
  have w2 : w < 1 := by
    have : w * N < 1 * N := by nlinarith
    exact lt_of_mul_lt_mul_right this N0.le
  have w3 : w * d ≤ w * N := mul_le_mul_of_nonneg_left t3 w0.le
  by_cases hc : |a / rate D - 1| ≤ e
  · have q := tilt_change h h0 h3 (hc.trans e1)
    have q1 : tilt D a ≤ -(3 * N * e) := by
      have := mul_le_mul_of_nonneg_left hc N0.le
      change _ - T ≤ N * _ at q
      linarith
    have q2 : w * d / 2 < 3 * N * e := by nlinarith
    have q3 : w * tilt D a + w ^ 2 * d / 2 < 0 := by
      have := mul_le_mul_of_nonneg_left q1 w0.le
      have := mul_lt_mul_of_pos_left q2 w0
      nlinarith
    linarith
  · push Not at hc
    have q1 := gap_far (div_pos ha h3) e0 e1 hc
    have q2 := constant_gap h hk ha
    have q3 := mul_le_mul_of_nonneg_left q1 h1.le
    have q4 := mul_le_mul_of_nonneg_left t2 w0.le
    have q5 : w ^ 2 * d / 2 ≤ w * N / 2 := by
      have : w * d ≤ 1 * N := w3.trans (mul_le_mul_of_nonneg_right w2.le N0.le)
      have := mul_le_mul_of_nonneg_left this w0.le
      nlinarith
    change _ = d * _ at q2
    have q6 : d * (e ^ 2 / 3) = 3 / 2 * (2 / 9 * d * e ^ 2) := by ring
    linarith
end

/-! ## Theorem 7c -/

/-- The factor of `exp (-b)` in the page's `ω`. -/
noncomputable def share : Family → ℝ
  | .largest => 1 / 2
  | _ => 1

/-- **The set `K` of the page**, for a least `ω`, `low`. In Theorem 7c it is `least D`. -/
noncomputable def Room (F : Family) (D : ι → LineRow) (low kap del : ℝ) : Set (ℝ × ℝ) :=
  {q | rate D / exp 1 ≤ q.1 ∧ q.1 ≤ 2 * fails D / (kap * del) * log (2 * time D / (kap * del)) ∧ low ≤ share F * exp (-q.2) ∧ -q.2 / q.1 ≤ failMean D + 1 / rate D}

/-- What the page asks of `n₁`, `n₂`, `κ` and `δ`: the failures at the earliest time `y` have the weight `n₁`, the row `j` ends last, `κ = min (n₁, n₂ / 2)`
and `δ` is the time from its entry, or from `y`, to its end. -/
structure Spread (D : ι → LineRow) (kap del : ℝ) : Prop where
  is : ∃ (y : ℝ) (j i₀ : ι), (D i₀).seen = .at y ∧ (∀ i x, (D i).seen = .at x → y ≤ x) ∧ (∀ i, (D i).starts ≤ (D j).starts) ∧
    kap = min (∑ i, if (D i).starts.toReal = y then failed (D i) else 0) ((D j).n / 2) ∧ del = (D j).starts.toReal - max (D j).l.toReal y

lemma share_rises {F : Family} (hF : Levels F) : Rises F.law (share F) := by
  rcases hF with rfl | rfl; exacts [logistic_rises, largest_rises]

/-- `K` is closed and bounded. -/
theorem room_compact (F : Family) (h : Late D) (hk : SomeKnown D) (hs : 0 < share F) {low : ℝ} (l0 : 0 < low) (kap del : ℝ) : IsCompact (Room F D low kap del) := by
  have h3 := rate_pos h hk
  set A := 2 * fails D / (kap * del) * log (2 * time D / (kap * del))
  set C := failMean D + 1 / rate D
  have a0 : 0 < rate D / exp 1 := by positivity
  refine IsCompact.of_isClosed_subset ((isCompact_Icc (a := rate D / exp 1) (b := A)).prod (isCompact_Icc (a := -(A * max C 0)) (b := -log (low / share F)))) ?_ ?_
  · have : Room F D low kap del = {q | rate D / exp 1 ≤ q.1} ∩ ({q | q.1 ≤ A} ∩ ({q | low ≤ share F * exp (-q.2)} ∩ {q | rate D / exp 1 ≤ q.1 ∧ -q.2 ≤ C * q.1})) := by
      ext q
      simp only [Room, mem_ofPred_eq, mem_inter_iff]
      constructor
      · rintro ⟨q1, q2, q3, q4⟩; exact ⟨q1, q2, q3, q1, (div_le_iff₀ (a0.trans_le q1)).mp q4⟩
      · rintro ⟨q1, q2, q3, -, q4⟩; exact ⟨q1, q2, q3, (div_le_iff₀ (a0.trans_le q1)).mpr q4⟩
    rw [this]
    have c1 : Continuous fun q : ℝ × ℝ => share F * exp (-q.2) := by fun_prop
    have c2 : Continuous fun q : ℝ × ℝ => -q.2 := by fun_prop
    have c3 : Continuous fun q : ℝ × ℝ => C * q.1 := by fun_prop
    refine (isClosed_le continuous_const continuous_fst).inter ((isClosed_le continuous_fst continuous_const).inter ((isClosed_le continuous_const c1).inter ?_))
    exact (isClosed_le continuous_const continuous_fst).inter (isClosed_le c2 c3)
  · rintro ⟨a, b⟩ ⟨q1, q2, q3, q4⟩
    have ap : 0 < a := a0.trans_le q1
    refine ⟨⟨q1, q2⟩, ?_, ?_⟩
    · have k1 : -b ≤ C * a := (div_le_iff₀ ap).mp q4
      have k2 : C * a ≤ max C 0 * A := (mul_le_mul_of_nonneg_right (le_max_left C 0) ap.le).trans (mul_le_mul_of_nonneg_left q2 (le_max_right C 0))
      show -(A * max C 0) ≤ b; linarith
    · have k1 : low / share F ≤ exp (-b) := by rw [div_le_iff₀ hs]; linarith [mul_comm (share F) (exp (-b))]
      have k2 := log_le_log (by positivity) k1
      rw [log_exp] at k2; show b ≤ -log (low / share F); linarith

/-- **Every member outside `K` is below `B`**, if those with an `ω` below `low` are. -/
theorem outside_room {F : Family} (hF : Levels F) (h : Late D) (hk : SomeKnown D) (ht : ¬∃ t : ℝ, Explains D t) {low : ℝ}
    (hlow : ∀ a b, 0 < a → share F * exp (-b) < low → F.law.lik D a b < bestConstant D)
    {kap del : ℝ} (hS : Spread D kap del) {a b : ℝ} (ha : 0 < a) (hq : (a, b) ∉ Room F D low kap del) : F.law.lik D a b < bestConstant D := by
  have hR := share_rises hF
  have hT := F.tame
  simp only [Room, mem_ofPred_eq, not_and_or, not_le] at hq
  rcases hq with q | q | q | q
  · exact outside_small hR hT h hk ha q.le b
  · obtain ⟨y, j, i0, e, hy, hj, rfl, rfl⟩ := hS.is
    -- the earliest failure is before the last age, or it would explain every row
    have hyv : y < (D j).starts.toReal := by
      obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h j
      rw [late_starts hs, EReal.toReal_coe]
      have le : ∀ i, (D i).starts ≤ (p : EReal) := fun i => (hj i).trans (late_starts hs).le
      by_contra hc
      push Not at hc
      refine ht ⟨y, TruncatedOneTime.explains_iff.mpr fun i => ⟨fun _ => (le i).trans (EReal.coe_le_coe_iff.mpr hc), fun hlt => ?_⟩⟩
      obtain ⟨l', p', hlp', hn', hl', hr', hs'⟩ := h i
      rcases hs' with e' | e'
      · simpa [LineRow.stops, e'] using hy i p' e'
      · simp [LineRow.stops, e', hr'] at hlt
    have n1 : 0 < ∑ i, if (D i).starts.toReal = y then failed (D i) else 0 := by
      refine Finset.sum_pos' (fun i _ => by split_ifs; exacts [failed_nonneg h i, le_rfl]) ⟨i0, Finset.mem_univ i0, ?_⟩
      rw [ite_eq_left (by simp [LineRow.starts, e]), failed_at e]; exact n_pos h i0
    exact outside_large hR hT h hk rfl rfl hyv (lt_min n1 (by have := n_pos h j; positivity)) (min_le_left _ _) (min_le_right _ _) ha q b
  · exact hlow a b ha q
  · exact outside_late hR hT h hk ha q

/-- **When there is a highest point**, by the highest value on `K`. -/
theorem compare_of {F : Family} (hF : Levels F) (h : Late D) (hk : SomeKnown D) (ht : ¬∃ t : ℝ, Explains D t) {low : ℝ} (l0 : 0 < low)
    (hlow : ∀ a b, 0 < a → share F * exp (-b) < low → F.law.lik D a b < bestConstant D) {kap del : ℝ} (hS : Spread D kap del) :
    (F.law.HasBest D ↔ ∃ q ∈ Room F D low kap del, (∀ q' ∈ Room F D low kap del, F.law.lik D q'.1 q'.2 ≤ F.law.lik D q.1 q.2) ∧ bestConstant D ≤ F.law.lik D q.1 q.2) ∧
      ∀ a b, F.law.IsBest D a b → (a, b) ∈ Room F D low kap del := by
  have pos : Room F D low kap del ⊆ {q | 0 < q.1} := fun q hq => (div_pos (rate_pos h hk) (exp_pos 1)).trans_le hq.1
  have cont : ContinuousOn (fun q : ℝ × ℝ => F.law.lik D q.1 q.2) (Room F D low kap del) := (continuousOn_lik F.law (late_data h hk).legal).mono pos
  have inside : ∀ a b, 0 < a → bestConstant D ≤ F.law.lik D a b → (a, b) ∈ Room F D low kap del := fun a b ha hb => by
    by_contra hc; exact absurd (outside_room hF h hk ht hlow hS ha hc) (not_lt.mpr hb)
  constructor
  · rw [late_reaches_iff F h hk]
    constructor
    · rintro ⟨-, a, b, ha, hb⟩
      have m := inside a b ha hb
      obtain ⟨q, hq, top⟩ := (room_compact F h hk (share_rises hF).k_pos l0 kap del).exists_isMaxOn ⟨_, m⟩ cont
      have top' : ∀ q' ∈ Room F D low kap del, F.law.lik D q'.1 q'.2 ≤ F.law.lik D q.1 q.2 := fun q' hq' => top hq'
      have last : F.law.lik D a b ≤ F.law.lik D q.1 q.2 := top' (a, b) m
      exact ⟨q, hq, top', hb.trans last⟩
    · rintro ⟨q, hq, -, hb⟩; exact ⟨ht, q.1, q.2, pos hq, hb⟩
  · intro a b hb
    refine inside a b hb.1 ?_
    obtain ⟨-, a', b', ha', k'⟩ := (late_reaches_iff F h hk).mp ⟨a, b, hb⟩
    exact k'.trans (hb.2 a' b' ha')

/-- **Theorem 7c** of truncated.rst. For the Logistic, the LogLogistic on the log of the age and the GumbelLEV, with no single time that explains every row, `D < 0` and the ages counted from
the first entry (`0 ≤ l`): `K`, with the page's `ω₁`, is closed and bounded, every member outside it is below `B`, there is a highest point exactly if `K` is not empty and the highest value on it is
at least `B`, and every highest point is in `K`. -/
theorem compare_iff {F : Family} (hF : Levels F) (h : Late D) (hk : SomeKnown D) (h0 : ∀ i, 0 ≤ (D i).l) (ht : ¬∃ t : ℝ, Explains D t) (hD : tilt D (rate D) < 0)
    {kap del : ℝ} (hS : Spread D kap del) :
    IsCompact (Room F D (least D) kap del) ∧ (∀ a b, 0 < a → (a, b) ∉ Room F D (least D) kap del → F.law.lik D a b < bestConstant D) ∧
    (F.law.HasBest D ↔ ∃ q ∈ Room F D (least D) kap del, (∀ q' ∈ Room F D (least D) kap del, F.law.lik D q'.1 q'.2 ≤ F.law.lik D q.1 q.2) ∧ bestConstant D ≤ F.law.lik D q.1 q.2) ∧
      ∀ a b, F.law.IsBest D a b → (a, b) ∈ Room F D (least D) kap del := by
  have hN : 0 < units D := (fails_pos h hk).trans_le (tilt_bounds h h0 (rate_pos h hk)).2.2.1
  have l0 : 0 < least D := by unfold least; have := fails_pos h hk; have := hD.ne; positivity
  have hlow : ∀ a b, 0 < a → share F * exp (-b) < least D → F.law.lik D a b < bestConstant D := fun a b ha hb => outside_far (share_rises hF) h hk h0 hD ha hb
  exact ⟨room_compact F h hk (share_rises hF).k_pos l0 kap del, fun a b ha hq => outside_room hF h hk ht hlow hS ha hq, compare_of hF h hk ht l0 hlow hS⟩

end Surpyval.TruncatedBestCompare

#print axioms Surpyval.TruncatedBestCompare.room_compact
#print axioms Surpyval.TruncatedBestCompare.outside_room
#print axioms Surpyval.TruncatedBestCompare.compare_iff
