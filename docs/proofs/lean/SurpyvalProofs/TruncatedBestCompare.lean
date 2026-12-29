import SurpyvalProofs.TruncatedBestLate

/-!
# Every unit entered late, for the Logistic, the LogLogistic and the GumbelLEV: Theorem 7c

`docs/proofs/truncated.rst`, "Every unit entered late, for the Logistic, the LogLogistic and the GumbelLEV". `tilt D a` is the page's `D(a)`, and
`tilt D (rate D)` its `D`. With `D > 0` there is a highest point (`tilt_enough`, by Theorem 6 (a)). With `D < 0` every member outside a closed and bounded
set `Room`, which the data give, is below the best constant hazard, so what decides is the highest value on that set (Theorem 7c, `compare_iff`).
-/

open Real Set Filter Topology MeasureTheory

set_option linter.unusedSectionVars false

namespace Surpyval.TruncatedBestCompare

open TruncatedDefinitions TruncatedRates TruncatedLosses TruncatedLimits TruncatedLimitsRight TruncatedLimitsWhole TruncatedLimitsReached TruncatedFour TruncatedLateRatio
  TruncatedBestNear TruncatedBestLate

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## The numbers of the page -/

/-- The weight `d` of the failures, the time watched `𝒯`, the rate `H = d / 𝒯`, and the number of units `N`. -/
noncomputable def fails (D : ι → LineRow) : ℝ := ∑ i, failed (D i)
noncomputable def time (D : ι → LineRow) : ℝ := ∑ i, watched (D i)
noncomputable def rate (D : ι → LineRow) : ℝ := fails D / time D
noncomputable def units (D : ι → LineRow) : ℝ := ∑ i, (D i).n

/-- A row's part of `D(a)`. -/
noncomputable def tiltRow (a : ℝ) (row : LineRow) : ℝ :=
  row.n * (exp (-(a * row.l.toReal)) - exp (-(a * row.starts.toReal))) - failed row * exp (-(a * row.starts.toReal))

/-- **`D(a)` of the page**: the sum of `n (exp (-a l) - exp (-a p))`, less that of `n exp (-a y)` over the failures. -/
noncomputable def tilt (D : ι → LineRow) (a : ℝ) : ℝ := ∑ i, tiltRow a (D i)

/-- `L(a) = d log a - a 𝒯`, what a constant hazard `a` gives. -/
noncomputable def constant (D : ι → LineRow) (a : ℝ) : ℝ := fails D * log a - a * time D

lemma fails_pos (h : Late D) (hk : SomeKnown D) : 0 < fails D := failed_pos h.lateOr hk
lemma time_pos (h : Late D) (hk : SomeKnown D) : 0 < time D := late_watched h hk
lemma rate_pos (h : Late D) (hk : SomeKnown D) : 0 < rate D := div_pos (fails_pos h hk) (time_pos h hk)

lemma bestConstant_eq (h : Late D) (hk : SomeKnown D) : bestConstant D = constant D (rate D) := by
  rw [bestConstant, constant, rate]
  have := (time_pos h hk).ne'
  field_simp; simp only [fails, time]

/-- How far a constant hazard is from the best one. -/
lemma constant_gap (h : Late D) (hk : SomeKnown D) {a : ℝ} (ha : 0 < a) : bestConstant D - constant D a = fails D * (a / rate D - 1 - log (a / rate D)) := by
  have h1 := fails_pos h hk; have h2 := time_pos h hk; have h3 := rate_pos h hk
  rw [bestConstant_eq h hk, constant, constant, log_div ha.ne' h3.ne']
  have e : rate D * time D = fails D := div_mul_cancel₀ _ h2.ne'
  have e2 : fails D * (a / rate D) = a * time D := by rw [← e]; field_simp
  linear_combination -e - e2

lemma constant_le (h : Late D) (hk : SomeKnown D) {a : ℝ} (ha : 0 < a) : constant D a ≤ bestConstant D := by
  have k := log_le_sub_one_of_pos (div_pos ha (rate_pos h hk))
  have := mul_nonneg (fails_pos h hk).le (sub_nonneg.mpr k)
  have e := constant_gap h hk ha
  linarith

/-! ## `D > 0` is enough -/

/-- The laws of this part. -/
def Levels (F : Family) : Prop := F = .logistic ∨ F = .largest

lemma mean_exp {H : ℝ} (hH : 0 < H) (l : ℝ) : meanOver H (fun y => exp (-(H * y))) l ⊤ = exp (-(H * l)) / 2 := by
  rw [meanOver, cut_sub (fun y => (exp_beyond hH y).1) le_top, cut_fall hH le_top, (exp_beyond hH l).2]
  have := (exp_pos (-(H * l))).ne'
  simp only [beyond_top, fallChance, fade_coe, fade_top, sub_zero]; field_simp

/-- **`D_+ = D / 2`** for the logistic law and the largest value's. -/
lemma near_tilt (h : Late D) {H : ℝ} (hH : 0 < H) (lam : ℝ) : nearSum H lam (fun y => exp (-(H * y))) D = tilt D H / 2 := by
  rw [nearSum, tilt, Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
  have hp : (D i).starts = p := by rcases hs with e | e <;> simp [LineRow.starts, e]
  rw [nearAdd, ite_eq_right (by rw [hl]; exact EReal.coe_ne_bot l), tiltRow, hp, hl, hr, EReal.toReal_coe, EReal.toReal_coe, mean_exp hH]
  rcases hs with e | e
  · rw [failed_at e, e, meanSeen]; ring
  · rw [failed_within e, e, meanSeen, mean_exp hH]; ring

/-- **`D > 0` is enough** for the Logistic, the LogLogistic and the GumbelLEV. -/
theorem tilt_enough {F : Family} (hF : Levels F) (h : Late D) (hk : SomeKnown D) (ht : ¬∃ t : ℝ, Explains D t) (hD : 0 < tilt D (rate D)) : F.law.HasBest D := by
  have hH := rate_pos h hk
  have pos : 0 < nearSum (rate D) (pull F) (look (rate D) F) D := by
    rcases hF with rfl | rfl <;> · simp only [look]; rw [near_tilt h hH]; linarith
  obtain ⟨a, b, ha, k⟩ := (beside hH F).above hH h.lateOr.fair h.lateOr.fall pos
  rw [rate, fails, time, fall_late_best h.lateOr (fails_pos h hk) (time_pos h hk)] at k
  exact (late_reaches_iff F h hk).mpr ⟨ht, a, b, ha, k.le⟩

/-! ## What the two hazards have in common -/

/-- The hazard rises from 0 to 1: below `exp z`, at least a half after the mode, and beside 1 at the rate `om b exp (-a y)`. -/
structure Rises (L : Law) (k : ℝ) : Prop where
  k_pos : 0 < k
  below_one : ∀ z, haz L z ≤ 1
  below_exp : ∀ z, haz L z ≤ exp z
  half : ∀ z, 0 ≤ z → 1 / 2 ≤ haz L z
  past : ∀ {a b l p : ℝ}, 0 < a → l ≤ p → a * (p - l) - rise L a b l p ≤ k * exp (-b) * (exp (-(a * l)) - exp (-(a * p)))
  dens : ∀ a b p : ℝ, log (haz L (a * p + b)) ≤ -(k * exp (-b) * exp (-(a * p))) + (k * exp (-b) * exp (-(a * p))) ^ 2 / 2

lemma split_exp (a b y : ℝ) : exp (-(a * y + b)) = exp (-b) * exp (-(a * y)) := by rw [← exp_add]; congr 1; ring

lemma logistic_rises : Rises logistic 1 where
  k_pos := one_pos
  below_one z := by rw [haz_logistic]; exact (div_le_one (by positivity)).mpr (by linarith [exp_pos (-z)])
  below_exp z := by
    rw [haz_logistic, div_le_iff₀ (by positivity)]
    have : exp z * exp (-z) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos z]
  half z hz := by
    rw [haz_logistic, div_le_div_iff₀ (by norm_num) (by positivity)]
    have : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    linarith
  past {a b l p} ha hlp := by
    have S : ∀ z, log (1 - logistic.F z) = -z - log (1 + exp (-z)) := fun z => by
      have : 1 - logistic.F z = exp (-z) / (1 + exp (-z)) := by simp only [logistic]; have : 0 < 1 + exp (-z) := by positivity
                                                                field_simp; ring
      rw [this, log_div (exp_pos _).ne' (by positivity), log_exp]
    rw [rise, S, S, split_exp, split_exp, one_mul]
    set u := exp (-b) * exp (-(a * l)) with hu
    set v := exp (-b) * exp (-(a * p)) with hv
    have vp : 0 < v := by positivity
    have up : 0 < u := by positivity
    have uv : v ≤ u := mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by nlinarith)) (exp_pos _).le
    have k := log_le_sub_one_of_pos (show 0 < (1 + u) / (1 + v) by positivity)
    rw [log_div (by positivity) (by positivity)] at k
    have k2 : (1 + u) / (1 + v) - 1 ≤ u - v := by
      rw [div_sub_one (by positivity), div_le_iff₀ (by positivity)]; nlinarith
    have e : exp (-b) * (exp (-(a * l)) - exp (-(a * p))) = u - v := by rw [hu, hv]; ring
    rw [e]; linarith
  dens a b p := by
    rw [haz_logistic, split_exp, one_mul, one_div, log_inv]
    set u := exp (-b) * exp (-(a * p))
    have up : 0 ≤ u := by positivity
    have k := quadratic_le_exp_of_nonneg up
    -- `log (1 + u) ≥ u - u² / 2`
    have k1 : exp (u - u ^ 2 / 2) ≤ 1 + u := by
      have d : ∀ x, HasDerivAt (fun x => (1 + x) * exp (-(x - x ^ 2 / 2))) (x ^ 2 * exp (-(x - x ^ 2 / 2))) x := fun x => by
        have := ((hasDerivAt_id x).const_add 1).mul (((hasDerivAt_id x).sub ((hasDerivAt_pow 2 x).div_const 2)).neg.exp)
        refine this.congr_deriv ?_
        simp only [id, Pi.neg_apply, Pi.sub_apply]; push_cast; ring
      have mono : Monotone fun x => (1 + x) * exp (-(x - x ^ 2 / 2)) := monotone_of_deriv_nonneg (fun x => (d x).differentiableAt) fun x => by rw [(d x).deriv]; positivity
      have := mono up
      simp only at this
      norm_num at this
      have e : exp (u - u ^ 2 / 2) * exp (-(u - u ^ 2 / 2)) = 1 := by rw [← exp_add]; simp
      have q := exp_pos (u - u ^ 2 / 2)
      have e' : exp (u ^ 2 / 2 - u) = exp (-(u - u ^ 2 / 2)) := by congr 1; ring
      rw [e'] at this
      nlinarith
    have := log_le_log (exp_pos _) k1
    rw [log_exp] at this; linarith

/-- `2 sinh (u / 2) / u` rises from 1. -/
lemma sinh_over : MonotoneOn (fun u : ℝ => log (sinh (u / 2)) - log u) (Ioi 0) ∧ ∀ u : ℝ, 0 < u → log u ≤ log 2 + log (sinh (u / 2)) := by
  have lt : ∀ x : ℝ, 0 < x → x < sinh x := fun x hx => self_lt_sinh_iff.mpr hx
  constructor
  · have d : ∀ u ∈ Ioi (0 : ℝ), HasDerivAt (fun u : ℝ => log (sinh (u / 2)) - log u) (cosh (u / 2) * (1 / 2) / sinh (u / 2) - u⁻¹) u := fun u (hu : 0 < u) => by
      have s : 0 < sinh (u / 2) := sinh_pos_iff.mpr (by linarith)
      have e : HasDerivAt (fun u : ℝ => sinh (u / 2)) (cosh (u / 2) * (1 / 2)) u := (hasDerivAt_sinh (u / 2)).comp u ((hasDerivAt_id u).div_const 2)
      exact (e.log s.ne').sub (hasDerivAt_log hu.ne')
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun u hu => (d u hu).continuousAt.continuousWithinAt) (fun u hu => (d u (interior_subset hu)).differentiableAt.differentiableWithinAt) fun u hu => ?_
    have hu : 0 < u := interior_subset hu
    rw [(d u hu).deriv, sub_nonneg, inv_eq_one_div]
    have s : 0 < sinh (u / 2) := sinh_pos_iff.mpr (by linarith)
    rw [div_le_div_iff₀ hu s]
    -- `tanh x ≤ x`
    have t : sinh (u / 2) ≤ u / 2 * cosh (u / 2) := by
      have d2 : ∀ x, HasDerivAt (fun x => x * cosh x - sinh x) (x * sinh x) x := fun x => by
        refine (((hasDerivAt_id x).mul (hasDerivAt_cosh x)).sub (hasDerivAt_sinh x)).congr_deriv ?_; simp only [id]; ring
      have mono : MonotoneOn (fun x => x * cosh x - sinh x) (Ici 0) :=
        monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d2 x).continuousAt.continuousWithinAt) (fun x _ => (d2 x).differentiableAt.differentiableWithinAt) fun x hx => by
          have : 0 ≤ x := interior_subset hx
          rw [(d2 x).deriv]; exact mul_nonneg this (sinh_nonneg_iff.mpr this)
      have := mono (mem_Ici.mpr le_rfl) (mem_Ici.mpr (by linarith : 0 ≤ u / 2)) (by linarith)
      simp at this; linarith
    linarith
  · intro u hu
    have s := lt (u / 2) (by linarith)
    rw [← log_mul two_ne_zero (by linarith : (0 : ℝ) < sinh (u / 2)).ne']
    exact log_le_log hu (by linarith)

lemma largest_haz (z : ℝ) : haz largest z = exp (-z) / (exp (exp (-z)) - 1) := by
  have h1 : 1 < exp (exp (-z)) := one_lt_exp_iff.mpr (exp_pos _)
  simp only [haz, largest]
  rw [exp_neg (exp (-z))]
  have := exp_pos (exp (-z)); have h2 : exp (exp (-z)) - 1 ≠ 0 := by linarith
  have h3 : 1 - (exp (exp (-z)))⁻¹ ≠ 0 := by
    rw [sub_ne_zero]; intro hc; have := inv_lt_one_of_one_lt₀ h1; linarith
  field_simp

lemma exp_sub_one (u : ℝ) : exp u - 1 = 2 * sinh (u / 2) * exp (u / 2) := by
  rw [sinh_eq]
  have e1 : exp u = exp (u / 2) * exp (u / 2) := by rw [← exp_add]; congr 1; ring
  have e2 : exp (-(u / 2)) * exp (u / 2) = 1 := by rw [← exp_add]; simp
  rw [e1]; linear_combination e2

lemma largest_rises : Rises largest (1 / 2) where
  k_pos := by norm_num
  below_one z := by
    have h1 := add_one_le_exp (exp (-z)); have h2 := exp_pos (-z)
    rw [largest_haz, div_le_one (by linarith)]; linarith
  below_exp z := by
    have u := exp_pos (-z)
    have h1 := quadratic_le_exp_of_nonneg u.le
    rw [largest_haz, div_le_iff₀ (by nlinarith)]
    have e : exp z * exp (-z) = 1 := by rw [← exp_add]; simp
    have p := exp_pos z
    -- `u² ≤ e^u - 1`
    have k : exp (-z) ^ 2 ≤ exp (exp (-z)) - 1 := by
      set x := exp (-z)
      have h3 : exp x = exp (x / 2) * exp (x / 2) := by rw [← exp_add]; congr 1; ring
      have h4 := quadratic_le_exp_of_nonneg (show 0 ≤ x / 2 by linarith)
      set t := x / 2 with ht
      have t0 : 0 < t := by positivity
      have h5 : (1 + t + t ^ 2 / 2) * (1 + t + t ^ 2 / 2) ≤ exp t * exp t := mul_le_mul h4 h4 (by positivity) (exp_pos _).le
      have h6 : 0 ≤ t * (1 + (1 - t) ^ 2) + t ^ 4 / 4 := by positivity
      have e6 : x = 2 * t := by rw [ht]; ring
      rw [h3, e6]; nlinarith
    nlinarith
  half z hz := by
    rw [largest_haz]
    have u := exp_pos (-z)
    have u1 : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have h1 := add_one_le_exp (exp (-z))
    rw [div_le_div_iff₀ (by norm_num) (by linarith)]
    have k := exp_bound' u.le u1 (n := 2) (by norm_num)
    norm_num [Finset.sum_range_succ] at k
    nlinarith
  past {a b l p} ha hlp := by
    have S : ∀ z, log (1 - largest.F z) = log 2 + log (sinh (exp (-z) / 2)) - exp (-z) / 2 := fun z => by
      have s : 0 < sinh (exp (-z) / 2) := sinh_pos_iff.mpr (by positivity)
      have : 1 - largest.F z = 2 * sinh (exp (-z) / 2) * exp (-(exp (-z) / 2)) := by
        simp only [largest]
        have e := exp_sub_one (exp (-z))
        have e1 : exp (-exp (-z)) = exp (-(exp (-z) / 2)) * exp (-(exp (-z) / 2)) := by rw [← exp_add]; congr 1; ring
        have e2 : exp (exp (-z)) * exp (-(exp (-z) / 2)) = exp (exp (-z) / 2) := by rw [← exp_add]; congr 1; ring
        have e3 : exp (exp (-z) / 2) * exp (-(exp (-z) / 2)) = 1 := by rw [← exp_add]; simp
        rw [e1, sinh_eq]; linear_combination -e3
      rw [this, log_mul (by positivity) (exp_pos _).ne', log_mul two_ne_zero s.ne', log_exp]; ring
    rw [rise, S, S]
    have m := sinh_over.1 (mem_Ioi.mpr (exp_pos (-(a * p + b)))) (mem_Ioi.mpr (exp_pos (-(a * l + b)))) (exp_le_exp.mpr (by nlinarith))
    simp only [log_exp] at m
    rw [split_exp a b l, split_exp a b p] at *
    linarith
  dens a b p := by
    have s : 0 < sinh (exp (-(a * p + b)) / 2) := sinh_pos_iff.mpr (by positivity)
    rw [largest_haz, exp_sub_one, log_div (exp_pos _).ne' (by positivity), log_mul (by positivity) (exp_pos _).ne', log_mul two_ne_zero s.ne', log_exp (exp (-(a * p + b)) / 2)]
    have k := sinh_over.2 _ (exp_pos (-(a * p + b)))
    rw [split_exp a b p] at *
    have : 0 ≤ (1 / 2 * exp (-b) * exp (-(a * p))) ^ 2 / 2 := by positivity
    linarith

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
    simpa only [late_starts hs, hl', EReal.toReal_coe] using this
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
lemma fade_change {a H x c : ℝ} (hx : 0 ≤ x) (hc : 0 < c) (h1 : c ≤ a) (h2 : c ≤ H) (haH : a ≤ H) : 0 ≤ exp (-(a * x)) - exp (-(H * x)) ∧ exp (-(a * x)) - exp (-(H * x)) ≤ (H - a) / (exp 1 * c) := by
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
    have q5 : w ^ 2 * d / 2 ≤ w * N / 2 := by nlinarith
    change _ = d * _ at q2
    nlinarith
end

/-! ## Theorem 7c -/

/-- The factor of `exp (-b)` in the page's `ω`. -/
noncomputable def share : Family → ℝ
  | .largest => 1 / 2
  | _ => 1

/-- **The set `K` of the page**, from the earliest failure `y` and a row `j` that ends last. -/
noncomputable def Room (F : Family) (D : ι → LineRow) (kap del : ℝ) : Set (ℝ × ℝ) :=
  {q | rate D / exp 1 ≤ q.1 ∧ q.1 ≤ 2 * fails D / (kap * del) * log (2 * time D / (kap * del)) ∧ least D ≤ share F * exp (-q.2) ∧ -q.2 / q.1 ≤ failMean D + 1 / rate D}

/-- What the page asks of `n₁`, `n₂`, `κ` and `δ`: the failures at the earliest time `y` have the weight `n₁`, the row `j` ends last, `κ = min (n₁, n₂ / 2)`
and `δ` is the time from its entry, or from `y`, to its end. -/
structure Spread (D : ι → LineRow) (kap del : ℝ) : Prop where
  is : ∃ (y : ℝ) (j i₀ : ι), (D i₀).seen = .at y ∧ (∀ i x, (D i).seen = .at x → y ≤ x) ∧ (∀ i, (D i).starts ≤ (D j).starts) ∧
    kap = min (∑ i, if (D i).starts.toReal = y then failed (D i) else 0) ((D j).n / 2) ∧ del = (D j).starts.toReal - max (D j).l.toReal y

lemma share_rises {F : Family} (hF : Levels F) : Rises F.law (share F) := by
  rcases hF with rfl | rfl; exacts [logistic_rises, largest_rises]

/-- `K` is closed and bounded. -/
theorem room_compact (F : Family) (h : Late D) (hk : SomeKnown D) (hD : tilt D (rate D) ≠ 0) (hN : 0 < units D) (hs : 0 < share F) (kap del : ℝ) : IsCompact (Room F D kap del) := by
  have h3 := rate_pos h hk
  have l0 : 0 < least D := by unfold least; have := fails_pos h hk; positivity
  set A := 2 * fails D / (kap * del) * log (2 * time D / (kap * del))
  set C := failMean D + 1 / rate D
  have a0 : 0 < rate D / exp 1 := by positivity
  refine IsCompact.of_isClosed_subset ((isCompact_Icc (a := rate D / exp 1) (b := A)).prod (isCompact_Icc (a := -(A * max C 0)) (b := -log (least D / share F)))) ?_ ?_
  · have : Room F D kap del = {q | rate D / exp 1 ≤ q.1} ∩ ({q | q.1 ≤ A} ∩ ({q | least D ≤ share F * exp (-q.2)} ∩ {q | rate D / exp 1 ≤ q.1 ∧ -q.2 ≤ C * q.1})) := by
      ext q
      simp only [Room, mem_setOf_eq, mem_inter_iff]
      constructor
      · rintro ⟨q1, q2, q3, q4⟩; exact ⟨q1, q2, q3, q1, (div_le_iff₀ (a0.trans_le q1)).mp q4⟩
      · rintro ⟨q1, q2, q3, -, q4⟩; exact ⟨q1, q2, q3, (div_le_iff₀ (a0.trans_le q1)).mpr q4⟩
    rw [this]
    refine (isClosed_le continuous_const continuous_fst).inter ((isClosed_le continuous_fst continuous_const).inter ((isClosed_le continuous_const (by fun_prop)).inter ?_))
    exact (isClosed_le continuous_const continuous_fst).inter (isClosed_le (by fun_prop) (by fun_prop))
  · rintro ⟨a, b⟩ ⟨q1, q2, q3, q4⟩
    have ap : 0 < a := a0.trans_le q1
    refine ⟨⟨q1, q2⟩, ?_, ?_⟩
    · have k1 : -b ≤ C * a := (div_le_iff₀ ap).mp q4
      have k2 : C * a ≤ max C 0 * A := (mul_le_mul_of_nonneg_right (le_max_left C 0) ap.le).trans (mul_le_mul_of_nonneg_left q2 (le_max_right C 0))
      show -(A * max C 0) ≤ b; linarith
    · have k1 : least D / share F ≤ exp (-b) := by rw [div_le_iff₀ hs]; linarith [mul_comm (share F) (exp (-b))]
      have k2 := log_le_log (by positivity) k1
      rw [log_exp] at k2; show b ≤ -log (least D / share F); linarith

/-- **Theorem 7c, every member outside `K` is below `B`**, the ages counted from the first entry (`0 ≤ l`). -/
theorem outside_room {F : Family} (hF : Levels F) (h : Late D) (hk : SomeKnown D) (h0 : ∀ i, 0 ≤ (D i).l) (ht : ¬∃ t : ℝ, Explains D t) (hD : tilt D (rate D) < 0)
    {kap del : ℝ} (hS : Spread D kap del) {a b : ℝ} (ha : 0 < a) (hq : (a, b) ∉ Room F D kap del) : F.law.lik D a b < bestConstant D := by
  have hR := share_rises hF
  have hT := F.tame
  simp only [Room, mem_setOf_eq, not_and_or, not_le] at hq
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
  · exact outside_far hR h hk h0 hD ha q
  · exact outside_late hR hT h hk ha q

/-- **Theorem 7c** of truncated.rst. For the Logistic, the LogLogistic on the log of the age and the GumbelLEV, with no single time that explains every row, `D < 0` and the ages counted from
the first entry: there is a highest point exactly if `K` is not empty and the highest value on it is at least `B`; and every highest point is in `K`. -/
theorem compare_iff {F : Family} (hF : Levels F) (h : Late D) (hk : SomeKnown D) (h0 : ∀ i, 0 ≤ (D i).l) (ht : ¬∃ t : ℝ, Explains D t) (hD : tilt D (rate D) < 0)
    {kap del : ℝ} (hS : Spread D kap del) :
    (F.law.HasBest D ↔ ∃ q ∈ Room F D kap del, (∀ q' ∈ Room F D kap del, F.law.lik D q'.1 q'.2 ≤ F.law.lik D q.1 q.2) ∧ bestConstant D ≤ F.law.lik D q.1 q.2) ∧
      ∀ a b, F.law.IsBest D a b → (a, b) ∈ Room F D kap del := by
  have hN : 0 < units D := (fails_pos h hk).trans_le (tilt_bounds h h0 (rate_pos h hk)).2.2.1
  have pos : ∀ q ∈ Room F D kap del, 0 < q.1 := fun q hq => (div_pos (rate_pos h hk) (exp_pos 1)).trans_le hq.1
  have inside : ∀ a b, 0 < a → bestConstant D ≤ F.law.lik D a b → (a, b) ∈ Room F D kap del := fun a b ha hb => by
    by_contra hc; exact absurd (outside_room hF h hk h0 ht hD hS ha hc) (not_lt.mpr hb)
  constructor
  · rw [late_reaches_iff F h hk]
    constructor
    · rintro ⟨-, a, b, ha, hb⟩
      have m := inside a b ha hb
      obtain ⟨q, hq, top⟩ := (room_compact F h hk hD.ne hN (share_rises hF).k_pos kap del).exists_isMaxOn ⟨_, m⟩
        ((continuousOn_lik F.law (late_data h hk).legal).mono pos)
      have top := isMaxOn_iff.mp top
      exact ⟨q, hq, top, hb.trans (top _ m)⟩
    · rintro ⟨q, hq, -, hb⟩; exact ⟨ht, q.1, q.2, pos q hq, hb⟩
  · intro a b hb
    refine inside a b hb.1 ?_
    obtain ⟨-, a', b', ha', k'⟩ := (late_reaches_iff F h hk).mp ⟨a, b, hb⟩
    exact k'.trans (hb.2 a' b' ha')

end Surpyval.TruncatedBestCompare

#print axioms Surpyval.TruncatedBestCompare.tilt_enough
#print axioms Surpyval.TruncatedBestCompare.room_compact
#print axioms Surpyval.TruncatedBestCompare.outside_room
#print axioms Surpyval.TruncatedBestCompare.compare_iff
