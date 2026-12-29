import SurpyvalProofs.NonparametricBoxesData

/-!
# Ceilings box by box

**Theorems 29, 30 and 31** of `docs/proofs/nonparametric.rst`, with the definitions of `NonparametricBoxesData.lean`.

* `boxes_ceiling`: Theorem 29. `boxes_tops_zero` and `boxes_tops_ceiling`: the two numbers `B` that the page names.
* `boxes_near_fit`: Theorem 30.
* `boxes_all`, `boxes_best`, `boxes_ratio`: Theorem 31 (i), (ii), (iii).
-/

set_option linter.unusedSectionVars false

open Set

namespace Surpyval.NonparametricBoxes

open NP

variable {ι κ J : Type*} [Fintype ι] [Fintype κ] [Fintype J]
variable {S : ι → Set κ} {V : J → Set κ} {w : ι → Option J} {n : ι → ℝ} {p q : κ → ℝ} {l u : J → ℝ}

lemma massOf_univ (p : κ → ℝ) : massOf p univ = ∑ k, p k := by simp [massOf]

lemma mass_le_one (hp : IsMass p) (A : Set κ) : massOf p A ≤ 1 := by
  rw [← hp.one, ← massOf_univ]; exact massOf_mono hp.nonneg (subset_univ _)

lemma window_none {i : ι} (hp : IsMass p) (h : w i = none) : massOf p (windowOf V w i) = 1 := by rw [windowOf, h]; exact (massOf_univ p).trans hp.one

lemma window_some {i : ι} {j : J} (h : w i = some j) : windowOf V w i = V j := by rw [windowOf, h]; rfl

lemma window_pos' (hR : IsRows S V w n) (hp : IsMass p) (h : Possible S p) (i : ι) : 0 < massOf p (windowOf V w i) := (h i).trans_le (massOf_mono hp.nonneg (hR.sub i))

/-- A row never adds more than 0. -/
lemma row_nonpos (hR : IsRows S V w n) (hp : IsMass p) (h : Possible S p) (i : ι) :
    n i * (Real.log (massOf p (S i)) - Real.log (massOf p (windowOf V w i))) ≤ 0 :=
  mul_nonpos_of_nonneg_of_nonpos (hR.pos i).le (sub_nonpos.2 (Real.log_le_log (h i) (massOf_mono hp.nonneg (hR.sub i))))

/-- `logLik` is the log of the likelihood of the rows. -/
lemma boxes_log_lik (hR : IsRows S V w n) (hp : IsMass p) (h : Possible S p) : Real.log (pieceLik S (windowOf V w) n p) = logLik S V w n p := by
  have hr : ∀ i, 0 < massOf p (S i) / massOf p (windowOf V w i) := fun i => div_pos (h i) (window_pos' hR hp h i)
  rw [pieceLik, Real.log_prod fun i _ => (Real.rpow_pos_of_pos (hr i) _).ne', logLik]
  exact Finset.sum_congr rfl fun i _ => by rw [Real.log_rpow (hr i), Real.log_div (h i).ne' (window_pos' hR hp h i).ne']

/-! ## The numbers `B` -/

/-- 0 is such a number for any rows of a window. -/
theorem boxes_tops_zero (hR : IsRows S V w n) {R : Finset ι} {j : J} (hj : ∀ i ∈ R, w i = some j) : Tops S V n R j 0 := fun p hp h =>
  Finset.sum_nonpos fun i hi => by have := row_nonpos hR hp h i; rwa [window_some (hj i hi)] at this

open Classical in
/-- The ceiling of Theorem 3 is one: from any masses `q` in the window (their sum need not be 1), with `m` at least each of the sums `∑ n / q (S i)` over the supports that hold a piece of the window. -/
theorem boxes_tops_ceiling (hR : IsRows S V w n) {R : Finset ι} {j : J} (hj : ∀ i ∈ R, w i = some j) (hq : ∀ i ∈ R, 0 < massOf q (S i)) {m : ℝ}
    (hm : ∀ k ∈ V j, ∑ i ∈ R, (if k ∈ S i then n i / massOf q (S i) else 0) ≤ m) (hne : R.Nonempty) :
    Tops S V n R j (∑ i ∈ R, n i * Real.log (massOf q (S i)) + (m - ∑ i ∈ R, n i)) := by
  intro p hp h
  obtain ⟨i0, hi0⟩ := hne
  have hV : 0 < massOf p (V j) := by have := window_pos' hR hp h i0; rwa [window_some (hj i0 hi0)] at this
  have row : ∀ i ∈ R, n i * (Real.log (massOf p (S i)) - Real.log (massOf p (V j))) ≤ n i * Real.log (massOf q (S i)) + (n i / massOf q (S i) * massOf p (S i) / massOf p (V j) - n i) := fun i hi => by
    have h1 := Real.log_le_sub_one_of_pos (div_pos (div_pos (h i) hV) (hq i hi))
    rw [Real.log_div (div_pos (h i) hV).ne' (hq i hi).ne', Real.log_div (h i).ne' hV.ne'] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 (hR.pos i).le
    have e : n i * (massOf p (S i) / massOf p (V j) / massOf q (S i) - 1) = n i / massOf q (S i) * massOf p (S i) / massOf p (V j) - n i := by field_simp
    rw [e] at h2; linarith
  have swap : ∑ i ∈ R, n i / massOf q (S i) * massOf p (S i) ≤ m * massOf p (V j) := by
    have e : ∑ i ∈ R, n i / massOf q (S i) * massOf p (S i) = ∑ k, p k * ∑ i ∈ R, if k ∈ S i then n i / massOf q (S i) else 0 := by
      simp only [massOf, Finset.mul_sum]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
    rw [e, massOf, Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    by_cases hk : k ∈ V j
    · rw [ite_eq_left hk, mul_comm m]; exact mul_le_mul_of_nonneg_left (hm k hk) (hp.nonneg k)
    · rw [ite_eq_right hk, mul_zero, Finset.sum_eq_zero, mul_zero]
      intro i hi
      exact ite_eq_right fun hS => hk (by have := hR.sub i hS; rwa [window_some (hj i hi)] at this)
  refine (Finset.sum_le_sum row).trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_div]
  have := (div_le_iff₀ hV).2 swap
  linarith

/-! ## Theorem 29 -/

/-- `-log` lies below its chord. -/
lemma neg_log_le_chord {a b x : ℝ} (ha : 0 < a) (hab : a < b) (hx : a ≤ x) (hxb : x ≤ b) : -Real.log x ≤ chordStart a b + chordSlope a b * x := by
  have hd : 0 < b - a := sub_pos.2 hab
  have h := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 ha) (mem_Ioi.2 (ha.trans hab)) (div_nonneg (sub_nonneg.2 hxb) hd.le) (div_nonneg (sub_nonneg.2 hx) hd.le)
    (by rw [← add_div]; rw [div_eq_one_iff_eq hd.ne']; ring)
  simp only [smul_eq_mul] at h
  have e : (b - x) / (b - a) * a + (x - a) / (b - a) * b = x := by field_simp; ring
  rw [e] at h
  have e2 : chordStart a b + chordSlope a b * x = -((b - x) / (b - a) * Real.log a + (x - a) / (b - a) * Real.log b) := by rw [chordStart, chordSlope]; field_simp; ring
  rw [e2]; linarith

/-- Sums over rows by their windows. -/
lemma sum_by_window (f : ι → ℝ) : ∑ i, f i = ∑ i, (if w i = none then f i else 0) + ∑ j, ∑ i ∈ rowsOf w j, f i := by
  classical
  have e : ∀ i, f i = (if w i = none then f i else 0) + ∑ j, if w i = some j then f i else 0 := fun i => by
    rcases h : w i with _ | j
    · simp
    · simp
  rw [Finset.sum_congr rfl fun i _ => e i, Finset.sum_add_distrib, Finset.sum_comm]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [rowsOf, Finset.sum_filter]

open Classical in
/-- **Theorem 29** of nonparametric.rst, the ceiling of a box. `G` holds each window whose lower end is 0, and `B j` tops its rows. `s i > 0` are any numbers for the rows without a window in `G`, and
`y`, `z` any numbers that are not below 0 (the page's `z j = 0` where the lower end is 0 is not needed). `m` is at least the page's `g_k` for every piece. No masses in the box are above the number on the right. -/
theorem boxes_ceiling (hR : IsRows S V w n) (hl : ∀ j, 0 ≤ l j) (hlu : ∀ j, l j < u j) (G : Finset J) (hG : ∀ j, l j = 0 → j ∈ G) {B : J → ℝ} (hB : ∀ j ∈ G, Tops S V n (rowsOf w j) j (B j))
    {s : ι → ℝ} (hs : ∀ i, 0 < s i) {y z : J → ℝ} (hy : ∀ j, 0 ≤ y j) (hz : ∀ j, 0 ≤ z j) {m : ℝ}
    (hm : ∀ k, (∑ i, if (∀ j ∈ G, w i ≠ some j) ∧ k ∈ S i then n i / s i else 0) + (∑ j, if j ∉ G ∧ k ∈ V j then countOf w n j * chordSlope (l j) (u j) else 0) -
      (∑ j, if k ∈ V j then y j - z j else 0) ≤ m)
    (hp : IsMass p) (h : Possible S p) (hbox : InBox V l u p) :
    logLik S V w n p ≤ ∑ j ∈ G, B j + (∑ i, if ∀ j ∈ G, w i ≠ some j then n i * (Real.log (s i) - 1) else 0) + (∑ j, if j ∉ G then countOf w n j * chordStart (l j) (u j) else 0) +
      ∑ j, (y j * u j - z j * l j) + m := by
  -- the rows, one by one: those of the windows of `G` are left together
  have outside : ∀ i, (∀ j ∈ G, w i ≠ some j) → n i * (Real.log (massOf p (S i)) - Real.log (massOf p (windowOf V w i))) ≤
      n i * (Real.log (s i) - 1) + n i / s i * massOf p (S i) + ∑ j, if w i = some j ∧ j ∉ G then n i * (chordStart (l j) (u j) + chordSlope (l j) (u j) * massOf p (V j)) else 0 := fun i hi => by
    have h1 := Real.log_le_sub_one_of_pos (div_pos (h i) (hs i))
    rw [Real.log_div (h i).ne' (hs i).ne'] at h1
    have h2 : n i * Real.log (massOf p (S i)) ≤ n i * (Real.log (s i) - 1) + n i / s i * massOf p (S i) := by
      have := mul_le_mul_of_nonneg_left h1 (hR.pos i).le
      have e : n i * (massOf p (S i) / s i - 1) = n i / s i * massOf p (S i) - n i := by ring
      rw [e] at this; linarith
    rcases hw : w i with _ | j
    · rw [window_none hp hw, Real.log_one, sub_zero]; simpa using h2
    · have hj : j ∉ G := fun hj => hi j hj hw
      have lj : 0 < l j := lt_of_le_of_ne (hl j) fun e => hj (hG j e.symm)
      have h3 := mul_le_mul_of_nonneg_left (neg_log_le_chord lj (hlu j) (hbox j).1 (hbox j).2) (hR.pos i).le
      have e : (∑ j', if some j = some j' ∧ j' ∉ G then n i * (chordStart (l j') (u j') + chordSlope (l j') (u j') * massOf p (V j')) else 0) =
          n i * (chordStart (l j) (u j) + chordSlope (l j) (u j) * massOf p (V j)) := by
        rw [Finset.sum_eq_single j (fun j' _ hne => ite_eq_right fun h => hne (Option.some.inj h.1).symm) fun h => absurd (Finset.mem_univ j) h]
        exact ite_eq_left ⟨rfl, hj⟩
      rw [e, window_some hw]; linarith
  have split : logLik S V w n p ≤ ∑ j ∈ G, B j + ∑ i, if ∀ j ∈ G, w i ≠ some j then
      (n i * (Real.log (s i) - 1) + n i / s i * massOf p (S i) + ∑ j, if w i = some j ∧ j ∉ G then n i * (chordStart (l j) (u j) + chordSlope (l j) (u j) * massOf p (V j)) else 0) else 0 := by
    let f : ι → ℝ := fun i => n i * (Real.log (massOf p (S i)) - Real.log (massOf p (windowOf V w i)))
    have e : ∀ i, f i = (∑ j ∈ G, if w i = some j then f i else 0) + if ∀ j ∈ G, w i ≠ some j then f i else 0 := fun i => by
      by_cases hi : ∀ j ∈ G, w i ≠ some j
      · rw [ite_eq_left hi, Finset.sum_eq_zero fun j hj => ite_eq_right (hi j hj), zero_add]
      · rw [ite_eq_right hi, add_zero]
        push Not at hi
        obtain ⟨j, hj, hw⟩ := hi
        rw [Finset.sum_eq_single_of_mem j hj fun j' _ hne => ite_eq_right fun h => hne (Option.some.inj (hw.symm.trans h)).symm, ite_eq_left hw]
    rw [logLik, Finset.sum_congr rfl fun i _ => e i, Finset.sum_add_distrib, Finset.sum_comm]
    refine add_le_add (Finset.sum_le_sum fun j hj => ?_) (Finset.sum_le_sum fun i _ => ?_)
    · refine le_trans (le_of_eq ?_) (hB j hj p hp h)
      rw [rowsOf, Finset.sum_filter]
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases hw : w i = some j
      · simp only [hw, if_true, f, window_some hw]
      · simp only [hw, if_false]
    · by_cases hi : ∀ j ∈ G, w i ≠ some j
      · rw [ite_eq_left hi, ite_eq_left hi]; exact outside i hi
      · rw [ite_eq_right hi, ite_eq_right hi]
  -- what does not hang on `p`, and what is linear in it
  have hN : ∀ c : J → ℝ, (∑ i, if ∀ j ∈ G, w i ≠ some j then ∑ j, (if w i = some j ∧ j ∉ G then n i * c j else 0) else 0) = ∑ j, if j ∉ G then countOf w n j * c j else 0 := fun c => by
    have e1 : ∀ i, (if ∀ j ∈ G, w i ≠ some j then ∑ j, (if w i = some j ∧ j ∉ G then n i * c j else 0) else 0) = ∑ j, if w i = some j ∧ j ∉ G then n i * c j else 0 := fun i => by
      by_cases hi : ∀ j ∈ G, w i ≠ some j
      · rw [ite_eq_left hi]
      · rw [ite_eq_right hi]
        push Not at hi
        obtain ⟨j, hj, hw⟩ := hi
        exact (Finset.sum_eq_zero fun j' _ => ite_eq_right fun h => h.2 (by rw [← Option.some.inj (hw.symm.trans h.1)]; exact hj)).symm
    rw [Finset.sum_congr rfl fun i _ => e1 i, Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hj : j ∉ G
    · rw [ite_eq_left hj, countOf, Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => by by_cases hw : w i = some j <;> simp [hw, hj]
    · rw [ite_eq_right hj]; exact Finset.sum_eq_zero fun i _ => ite_eq_right fun h => hj h.2
  have hmass : ∀ c : J → ℝ, ∑ j, c j * massOf p (V j) = ∑ k, p k * ∑ j, if k ∈ V j then c j else 0 := fun c => by
    simp only [massOf, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => by split_ifs <;> ring
  have hbox' : 0 ≤ ∑ j, (y j * u j - z j * l j) - ∑ j, (y j - z j) * massOf p (V j) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_nonneg fun j _ => ?_
    have h1 := mul_nonneg (hy j) (sub_nonneg.2 (hbox j).2)
    have h2 := mul_nonneg (hz j) (sub_nonneg.2 (hbox j).1)
    linarith
  have linear : (∑ i, if ∀ j ∈ G, w i ≠ some j then n i / s i * massOf p (S i) else 0) + (∑ j, if j ∉ G then countOf w n j * (chordSlope (l j) (u j) * massOf p (V j)) else 0) -
      ∑ j, (y j - z j) * massOf p (V j) ≤ m := by
    have e1 : (∑ i, if ∀ j ∈ G, w i ≠ some j then n i / s i * massOf p (S i) else 0) = ∑ k, p k * ∑ i, if (∀ j ∈ G, w i ≠ some j) ∧ k ∈ S i then n i / s i else 0 := by
      simp only [massOf, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases hi : ∀ j ∈ G, w i ≠ some j
      · rw [ite_eq_left hi]
        exact Finset.sum_congr rfl fun k _ => by
          by_cases hk : k ∈ S i
          · rw [ite_eq_left hk, ite_eq_left ⟨hi, hk⟩, mul_comm]
          · rw [ite_eq_right hk, ite_eq_right fun h => hk h.2, mul_zero, mul_zero]
      · rw [ite_eq_right hi]
        exact (Finset.sum_eq_zero fun k _ => by rw [ite_eq_right fun h => hi h.1, mul_zero]).symm
    have e2 : (∑ j, if j ∉ G then countOf w n j * (chordSlope (l j) (u j) * massOf p (V j)) else 0) =
        ∑ k, p k * ∑ j, if j ∉ G ∧ k ∈ V j then countOf w n j * chordSlope (l j) (u j) else 0 := by
      have := hmass fun j => if j ∉ G then countOf w n j * chordSlope (l j) (u j) else 0
      refine Eq.trans (Finset.sum_congr rfl fun j _ => ?_) (this.trans (Finset.sum_congr rfl fun k _ => ?_))
      · split_ifs <;> ring
      · congr 1; exact Finset.sum_congr rfl fun j _ => by by_cases h1 : j ∉ G <;> by_cases h2 : k ∈ V j <;> simp [h1, h2]
    rw [e1, e2, hmass fun j => y j - z j, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    calc _ ≤ ∑ k, p k * m := Finset.sum_le_sum fun k _ => by have := mul_le_mul_of_nonneg_left (hm k) (hp.nonneg k); linarith
      _ = m := by rw [← Finset.sum_mul, hp.one, one_mul]
  refine split.trans ?_
  have e : (∑ i, if ∀ j ∈ G, w i ≠ some j then
      (n i * (Real.log (s i) - 1) + n i / s i * massOf p (S i) + ∑ j, if w i = some j ∧ j ∉ G then n i * (chordStart (l j) (u j) + chordSlope (l j) (u j) * massOf p (V j)) else 0) else 0) =
      (∑ i, if ∀ j ∈ G, w i ≠ some j then n i * (Real.log (s i) - 1) else 0) + (∑ i, if ∀ j ∈ G, w i ≠ some j then n i / s i * massOf p (S i) else 0) +
      ((∑ j, if j ∉ G then countOf w n j * chordStart (l j) (u j) else 0) + ∑ j, if j ∉ G then countOf w n j * (chordSlope (l j) (u j) * massOf p (V j)) else 0) := by
    have e3 : ((∑ j, if j ∉ G then countOf w n j * chordStart (l j) (u j) else 0) + ∑ j, if j ∉ G then countOf w n j * (chordSlope (l j) (u j) * massOf p (V j)) else 0) =
        ∑ j, if j ∉ G then countOf w n j * (chordStart (l j) (u j) + chordSlope (l j) (u j) * massOf p (V j)) else 0 := by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun j _ => by split_ifs <;> ring
    rw [e3, ← hN, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
  rw [e]; linarith

/-! ## Theorem 30 -/

/-- `log` beside its parabola at `x`, of the bend `c`: above it on a stretch where `1 / (x t) ≤ c`. -/
lemma log_above {a x y : ℝ} (ha : 0 < a) (hx : a ≤ x) (hy : a ≤ y) : Real.log x - Real.log y ≤ -((y - x) / x) + (y - x) ^ 2 / (2 * a ^ 2) := by
  have x0 := ha.trans_le hx
  let f : ℝ → ℝ := fun t => Real.log t - (t - x) / x + (t - x) ^ 2 / (2 * a ^ 2)
  have hd : ∀ t, 0 < t → HasDerivAt f (t⁻¹ - 1 / x + 2 * (t - x) / (2 * a ^ 2)) t := fun t ht => by
    have h1 := (hasDerivAt_id t).sub_const x
    have h2 := ((Real.hasDerivAt_log ht.ne').sub (h1.div_const x)).add ((h1.pow 2).div_const (2 * a ^ 2))
    exact (h2.congr_deriv (by simp)).congr_of_eventuallyEq (.of_forall fun s => by simp [f])
  have ed : ∀ t, 0 < t → t⁻¹ - 1 / x + 2 * (t - x) / (2 * a ^ 2) = (t - x) * (1 / a ^ 2 - 1 / (x * t)) := fun t ht => by field_simp; ring
  have hs : ∀ t, a ≤ t → 0 ≤ 1 / a ^ 2 - 1 / (x * t) := fun t ht =>
    sub_nonneg.2 (one_div_le_one_div_of_le (by positivity) (by rw [sq]; exact mul_le_mul hx ht ha.le x0.le))
  have hc : ∀ s : Set ℝ, (∀ t ∈ s, 0 < t) → ContinuousOn f s := fun s h t ht => (hd t (h t ht)).continuousAt.continuousWithinAt
  have key : f x ≤ f y := by
    rcases le_total x y with h | h
    · refine monotoneOn_of_deriv_nonneg (convex_Icc x y) (hc _ fun t ht => x0.trans_le ht.1) (fun t ht => ?_) (fun t ht => ?_) (left_mem_Icc.2 h) (right_mem_Icc.2 h) h
      · rw [interior_Icc] at ht; exact (hd t (x0.trans ht.1)).differentiableAt.differentiableWithinAt
      · rw [interior_Icc] at ht; rw [(hd t (x0.trans ht.1)).deriv, ed t (x0.trans ht.1)]
        exact mul_nonneg (sub_nonneg.2 ht.1.le) (hs t (hx.trans ht.1.le))
    · refine antitoneOn_of_deriv_nonpos (convex_Icc y x) (hc _ fun t ht => ha.trans_le (hy.trans ht.1)) (fun t ht => ?_) (fun t ht => ?_) (left_mem_Icc.2 h) (right_mem_Icc.2 h) h
      · rw [interior_Icc] at ht; exact (hd t (ha.trans_le (hy.trans ht.1.le))).differentiableAt.differentiableWithinAt
      · rw [interior_Icc] at ht; have t0 := ha.trans_le (hy.trans ht.1.le); rw [(hd t t0).deriv, ed t t0]
        exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 ht.2.le) (hs t (hy.trans ht.1.le))
  have e : f x = Real.log x := by simp [f]
  rw [e] at key
  show _ ≤ _
  simp only [f] at key; linarith

lemma log_below {b x y : ℝ} (x0 : 0 < x) (y0 : 0 < y) (hx : x ≤ b) (hy : y ≤ b) : Real.log y - Real.log x ≤ (y - x) / x - (y - x) ^ 2 / (2 * b ^ 2) := by
  have b0 := x0.trans_le hx
  let f : ℝ → ℝ := fun t => (t - x) / x - (t - x) ^ 2 / (2 * b ^ 2) - Real.log t
  have hd : ∀ t, 0 < t → HasDerivAt f (1 / x - 2 * (t - x) / (2 * b ^ 2) - t⁻¹) t := fun t ht => by
    have h1 := (hasDerivAt_id t).sub_const x
    have h2 := ((h1.div_const x).sub ((h1.pow 2).div_const (2 * b ^ 2))).sub (Real.hasDerivAt_log ht.ne')
    exact (h2.congr_deriv (by simp)).congr_of_eventuallyEq (.of_forall fun s => by simp [f])
  have ed : ∀ t, 0 < t → 1 / x - 2 * (t - x) / (2 * b ^ 2) - t⁻¹ = (t - x) * (1 / (x * t) - 1 / b ^ 2) := fun t ht => by field_simp; ring
  have hs : ∀ t, 0 < t → t ≤ b → 0 ≤ 1 / (x * t) - 1 / b ^ 2 := fun t t0 ht =>
    sub_nonneg.2 (one_div_le_one_div_of_le (mul_pos x0 t0) (by rw [sq]; exact mul_le_mul hx ht t0.le b0.le))
  have hc : ∀ s : Set ℝ, (∀ t ∈ s, 0 < t) → ContinuousOn f s := fun s h t ht => (hd t (h t ht)).continuousAt.continuousWithinAt
  have key : f x ≤ f y := by
    rcases le_total x y with h | h
    · refine monotoneOn_of_deriv_nonneg (convex_Icc x y) (hc _ fun t ht => x0.trans_le ht.1) (fun t ht => ?_) (fun t ht => ?_) (left_mem_Icc.2 h) (right_mem_Icc.2 h) h
      · rw [interior_Icc] at ht; exact (hd t (x0.trans ht.1)).differentiableAt.differentiableWithinAt
      · rw [interior_Icc] at ht; have t0 := x0.trans ht.1; rw [(hd t t0).deriv, ed t t0]
        exact mul_nonneg (sub_nonneg.2 ht.1.le) (hs t t0 (ht.2.le.trans hy))
    · refine antitoneOn_of_deriv_nonpos (convex_Icc y x) (hc _ fun t ht => y0.trans_le ht.1) (fun t ht => ?_) (fun t ht => ?_) (left_mem_Icc.2 h) (right_mem_Icc.2 h) h
      · rw [interior_Icc] at ht; exact (hd t (y0.trans ht.1)).differentiableAt.differentiableWithinAt
      · rw [interior_Icc] at ht; have t0 := y0.trans ht.1; rw [(hd t t0).deriv, ed t t0]
        exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 ht.2.le) (hs t t0 (ht.2.le.trans hx))
  have e : f x = -Real.log x := by simp [f]
  rw [e] at key
  simp only [f] at key; linarith

lemma massOf_sub (p q : κ → ℝ) (A : Set κ) : massOf (fun k => p k - q k) A = massOf p A - massOf q A := by
  rw [massOf, massOf, massOf, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun k _ => by split_ifs <;> ring

open Classical in
/-- The first-order change of the log-likelihood is the sum of the slopes times the changes. -/
lemma boxes_sum_slope (p v : κ → ℝ) : ∑ k, slope S V w n p k * v k = ∑ i, (n i * (massOf v (S i) / massOf p (S i)) - n i * (massOf v (windowOf V w i) / massOf p (windowOf V w i))) := by
  have e : ∀ (A : ι → Set κ), ∑ k, (∑ i, if k ∈ A i then n i / massOf p (A i) else 0) * v k = ∑ i, n i * (massOf v (A i) / massOf p (A i)) := fun A => by
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    generalize massOf p (A i) = a
    rw [massOf, Finset.sum_div, Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by split_ifs <;> ring
  simp only [slope, sub_mul, Finset.sum_sub_distrib]
  rw [e, e]

open Classical in
/-- **Theorem 30** of nonparametric.rst, near the fit. Every lower end is above 0, and `q` are masses in the box under which every row can have been seen, with the slopes `D k`. On a set `C` that holds `q` and
every `p` of the box that is as likely, each support has at most the mass `t i`, and each piece `k` of `O` at most `e k`; these have no mass at `q` and a slope below 0. If every `v` with the sum 0 meets the
page's condition, no masses of the box are higher than `q` by more than the greatest of 0 and the slopes outside `O` (`m`). The page asks `C` to be convex too, which is not needed. -/
theorem boxes_near_fit (hR : IsRows S V w n) (hl : ∀ j, 0 < l j) (hq : IsMass q) (hqS : Possible S q) (hqb : InBox V l u q) {C : Set (κ → ℝ)} (hqC : q ∈ C)
    (hC : ∀ p, IsMass p → Possible S p → InBox V l u p → logLik S V w n q ≤ logLik S V w n p → p ∈ C) {t : ι → ℝ} (ht : ∀ p ∈ C, ∀ i, massOf p (S i) ≤ t i)
    {O : Finset κ} (hO : ∀ k ∈ O, q k = 0 ∧ slope S V w n q k < 0) {e : κ → ℝ} (he : ∀ k ∈ O, 0 < e k) (heC : ∀ p ∈ C, ∀ k ∈ O, p k ≤ e k)
    (hcond : ∀ v : κ → ℝ, ∑ k, v k = 0 → ∑ j, countOf w n j * (massOf v (V j) / l j) ^ 2 ≤
      ∑ i, n i * (massOf v (S i) / t i) ^ 2 + 2 * ∑ k ∈ O, |slope S V w n q k| / e k * v k ^ 2)
    {m : ℝ} (hm0 : 0 ≤ m) (hm : ∀ k, k ∉ O → slope S V w n q k ≤ m) (hp : IsMass p) (hpS : Possible S p) (hpb : InBox V l u p) :
    logLik S V w n p ≤ logLik S V w n q + m := by
  rcases le_total (logLik S V w n p) (logLik S V w n q) with h | h
  · linarith
  have hpC := hC p hp hpS hpb h
  set v : κ → ℝ := fun k => p k - q k with hv
  have v0 : ∑ k, v k = 0 := by rw [hv, Finset.sum_sub_distrib, hp.one, hq.one, sub_self]
  set D := slope S V w n q with hD
  -- each row
  have rowS : ∀ i, n i * (Real.log (massOf p (S i)) - Real.log (massOf q (S i))) ≤ n i * (massOf v (S i) / massOf q (S i)) - n i * (massOf v (S i) / t i) ^ 2 / 2 := fun i => by
    have h1 := mul_le_mul_of_nonneg_left (log_below (hqS i) (hpS i) (ht q hqC i) (ht p hpC i)) (hR.pos i).le
    rw [hv, massOf_sub]
    refine h1.trans (le_of_eq ?_)
    rw [div_pow]; ring
  have rowW : ∀ i, n i * (Real.log (massOf q (windowOf V w i)) - Real.log (massOf p (windowOf V w i))) ≤ -(n i * (massOf v (windowOf V w i) / massOf q (windowOf V w i))) +
      ∑ j, if w i = some j then n i * (massOf v (V j) / l j) ^ 2 / 2 else 0 := fun i => by
    rcases hw : w i with _ | j
    · rw [window_none hp hw, window_none hq hw, hv, massOf_sub, window_none hp hw, window_none hq hw]; simp
    · rw [Finset.sum_eq_single j (fun j' _ hne => ite_eq_right fun h => hne (Option.some.inj h).symm) fun h => absurd (Finset.mem_univ j) h, ite_eq_left rfl, window_some hw]
      have h1 := mul_le_mul_of_nonneg_left (log_above (hl j) (hqb j).1 (hpb j).1) (hR.pos i).le
      rw [hv, massOf_sub]
      refine h1.trans (le_of_eq ?_)
      rw [div_pow]; ring
  have hN : ∑ i, ∑ j, (if w i = some j then n i * (massOf v (V j) / l j) ^ 2 / 2 else 0) = (∑ j, countOf w n j * (massOf v (V j) / l j) ^ 2) / 2 := by
    rw [Finset.sum_comm, Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [countOf, Finset.sum_mul, Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
  have sum1 : logLik S V w n p - logLik S V w n q ≤ ∑ k, D k * v k + ((∑ j, countOf w n j * (massOf v (V j) / l j) ^ 2) / 2 - (∑ i, n i * (massOf v (S i) / t i) ^ 2) / 2) := by
    rw [hD, boxes_sum_slope, ← hN, Finset.sum_div, logLik, logLik, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun i _ => by have := rowS i; have := rowW i; linarith
  have hDq : ∑ k, D k * q k = 0 := by
    rw [hD, boxes_sum_slope]
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [div_self (hqS i).ne', div_self (window_pos' hR hq hqS i).ne', sub_self]
  have hDv : ∑ k, D k * v k = ∑ k, D k * p k := by
    have : ∑ k, D k * v k = ∑ k, D k * p k - ∑ k, D k * q k := by rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun k _ => by rw [hv]; ring
    rw [this, hDq, sub_zero]
  have hOsum : ∑ k, D k * p k ≤ m - ∑ k ∈ O, |D k| / e k * v k ^ 2 := by
    have h1 : ∀ k, D k * p k ≤ m * p k - if k ∈ O then |D k| / e k * v k ^ 2 else 0 := fun k => by
      by_cases hk : k ∈ O
      · obtain ⟨q0, hneg⟩ := hO k hk
        rw [ite_eq_left hk, abs_of_neg hneg]
        have e1 : v k = p k := by rw [hv]; simp [q0]
        have p0 := hp.nonneg k
        have pe := heC p hpC k hk
        have e0 := he k hk
        have h2 : -D k / e k * v k ^ 2 ≤ -D k * p k := by
          rw [e1, div_mul_eq_mul_div, div_le_iff₀ e0]
          have := mul_le_mul_of_nonneg_left pe (mul_nonneg (neg_pos.2 hneg).le p0)
          nlinarith
        have := mul_nonneg hm0 p0
        linarith
      · rw [ite_eq_right hk, sub_zero]; exact mul_le_mul_of_nonneg_right (hm k hk) (hp.nonneg k)
    refine (Finset.sum_le_sum fun k _ => h1 k).trans (le_of_eq ?_)
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hp.one, mul_one, ← Finset.sum_filter, Finset.filter_mem_eq_inter, Finset.univ_inter]
  have := hcond v v0
  rw [hDv] at sum1
  linarith

/-! ## Theorem 31 -/

/-- **Theorem 31 (i)** of nonparametric.rst. Finitely many boxes hold all masses that are at least as likely as `q`, and in each box the likelihood is at most `H`. Then no masses have a likelihood above
`q`'s and the greatest `H`. (The likelihood, and not its log, so that masses under which a row could not have been seen are in it too.) -/
theorem boxes_all {K : Type*} {lo hi : K → J → ℝ} {H : K → ℝ} (hhold : ∀ p, IsMass p → pieceLik S (windowOf V w) n q ≤ pieceLik S (windowOf V w) n p → ∃ k, InBox V (lo k) (hi k) p)
    (hH : ∀ k p, IsMass p → InBox V (lo k) (hi k) p → pieceLik S (windowOf V w) n p ≤ H k) {m : ℝ} (hm : ∀ k, H k ≤ m) (hmq : pieceLik S (windowOf V w) n q ≤ m) (hp : IsMass p) :
    pieceLik S (windowOf V w) n p ≤ m := by
  rcases le_total (pieceLik S (windowOf V w) n p) (pieceLik S (windowOf V w) n q) with h | h
  · exact h.trans hmq
  · obtain ⟨k, hk⟩ := hhold p hp h
    exact (hH k p hp hk).trans (hm k)

/-- **Theorem 31 (ii)**. If besides every box with a lower end of 0 has an `H` that is at most `q`'s likelihood, there is a best answer. -/
theorem boxes_best {K : Type*} [Finite K] {lo hi : K → J → ℝ} {H : K → ℝ} (hR : IsRows S V w n) (hq : IsMass q) (hqS : Possible S q) (hlo : ∀ k j, 0 ≤ lo k j)
    (hhold : ∀ p, IsMass p → pieceLik S (windowOf V w) n q ≤ pieceLik S (windowOf V w) n p → ∃ k, InBox V (lo k) (hi k) p)
    (hH : ∀ k p, IsMass p → InBox V (lo k) (hi k) p → pieceLik S (windowOf V w) n p ≤ H k) (h0 : ∀ k, (∃ j, lo k j = 0) → H k ≤ pieceLik S (windowOf V w) n q) :
    ∃ p, IsMass p ∧ PieceBest S (windowOf V w) n p := by
  classical
  let A : Set (κ → ℝ) := {p | IsMass p ∧ ∃ k, (∀ j, 0 < lo k j) ∧ InBox V (lo k) (hi k) p}
  have hclosed : IsClosed A := by
    have e : A = (⋂ k, {p : κ → ℝ | 0 ≤ p k}) ∩ {p | ∑ k, p k = 1} ∩ ⋃ k : {k // ∀ j, 0 < lo k j}, ⋂ j, ({p | lo k j ≤ massOf p (V j)} ∩ {p | massOf p (V j) ≤ hi k j}) := by
      ext p
      simp only [A, mem_ofPred_eq, mem_inter_iff, mem_iInter, mem_iUnion, InBox, Subtype.exists, exists_prop]
      exact ⟨fun ⟨h1, h2⟩ => ⟨⟨h1.nonneg, h1.one⟩, h2⟩, fun ⟨⟨h1, h2⟩, h3⟩ => ⟨⟨h1, h2⟩, h3⟩⟩
    rw [e]
    refine ((isClosed_iInter fun k => isClosed_le continuous_const (continuous_apply k)).inter (isClosed_eq (continuous_finsetSum _ fun k _ => continuous_apply k) continuous_const)).inter ?_
    exact isClosed_iUnion_of_finite fun k => isClosed_iInter fun j => (isClosed_le continuous_const (continuous_massOf _)).inter (isClosed_le (continuous_massOf _) continuous_const)
  have hcompact : IsCompact A := (isCompact_univ_pi fun _ : κ => isCompact_Icc (a := (0 : ℝ)) (b := 1)).of_isClosed_subset hclosed fun p hp k _ =>
    ⟨hp.1.nonneg k, hp.1.one ▸ Finset.single_le_sum (f := p) (fun k _ => hp.1.nonneg k) (Finset.mem_univ k)⟩
  have hWA : ∀ p ∈ A, ∀ i, 0 < massOf p (windowOf V w i) := fun p ⟨hp, k, hk, hb⟩ i => by
    rcases hw : w i with _ | j
    · rw [window_none hp hw]; exact one_pos
    · rw [window_some hw]; exact (hk j).trans_le (hb j).1
  have hcont : ContinuousOn (pieceLik S (windowOf V w) n) A :=
    continuousOn_finsetProd _ fun i _ => ((continuous_massOf _).continuousOn.div (continuous_massOf _).continuousOn fun p hp => (hWA p hp i).ne').rpow_const fun _ _ => Or.inr (hR.pos i).le
  -- a highest point among the masses with the sum 1
  have key : ∃ p, IsMass p ∧ (∀ i, 0 < massOf p (windowOf V w i)) ∧ ∀ p', IsMass p' → pieceLik S (windowOf V w) n p' ≤ pieceLik S (windowOf V w) n p := by
    have out : ∀ p', IsMass p' → p' ∉ A → pieceLik S (windowOf V w) n p' ≤ pieceLik S (windowOf V w) n q := fun p' hp' hA => by
      by_contra hc
      obtain ⟨k, hk⟩ := hhold p' hp' (not_le.1 hc).le
      have : ∃ j, lo k j = 0 := by
        by_contra hne
        push Not at hne
        exact hA ⟨hp', k, fun j => lt_of_le_of_ne (hlo k j) (hne j).symm, hk⟩
      exact hc ((hH k p' hp' hk).trans (h0 k this))
    by_cases hA : ∃ p ∈ A, pieceLik S (windowOf V w) n q ≤ pieceLik S (windowOf V w) n p
    · obtain ⟨p1, hp1, h1⟩ := hA
      obtain ⟨p, hp, hmax⟩ := hcompact.exists_isMaxOn ⟨p1, hp1⟩ hcont
      refine ⟨p, hp.1, hWA p hp, fun p' hp' => ?_⟩
      by_cases h : p' ∈ A
      · exact hmax h
      · exact (out p' hp' h).trans (h1.trans (hmax hp1))
    · push Not at hA
      refine ⟨q, hq, window_pos' hR hq hqS, fun p' hp' => ?_⟩
      by_cases h : p' ∈ A
      · exact (hA p' h).le
      · exact out p' hp' h
  obtain ⟨p, hp, hW, hmax⟩ := key
  refine ⟨p, hp, hp.nonneg, hW, fun p' hp' hW' => ?_⟩
  -- the sum does not matter
  rcases isEmpty_or_nonempty ι with _ | ⟨⟨i⟩⟩
  · simp [pieceLik]
  have s0 : 0 < ∑ k, p' k := (hW' i).trans_le (by rw [← massOf_univ]; exact massOf_mono hp' (subset_univ _))
  have hm : IsMass fun k => (∑ k, p' k)⁻¹ * p' k := ⟨fun k => mul_nonneg (inv_nonneg.2 s0.le) (hp' k), by rw [← Finset.mul_sum, inv_mul_cancel₀ s0.ne']⟩
  rw [← pieceLik_scale (n := n) hR.sub (a := fun _ => (∑ k, p' k)⁻¹) (fun _ => inv_pos.2 s0) (q := fun k => (∑ k, p' k)⁻¹ * p' k) fun _ _ _ => rfl]
  exact hmax _ hm

open Classical in
/-- **Theorem 31 (iii)**. Where the log-likelihood is at least `c`, a row `i` with the window `V j` has a ratio of at least `c` less what the rows of the other windows and the other rows of this one can add. -/
theorem boxes_ratio (hR : IsRows S V w n) (hp : IsMass p) (h : Possible S p) {c : ℝ} (hc : c ≤ logLik S V w n p) {B : J → ℝ} (hB : ∀ j, Tops S V n (rowsOf w j) j (B j))
    {i : ι} {j : J} (hw : w i = some j) {b : ℝ} (hb : Tops S V n ((rowsOf w j).erase i) j b) :
    c - ∑ j' ∈ Finset.univ.erase j, B j' - b ≤ n i * Real.log (massOf p (S i) / massOf p (V j)) := by
  have hi : i ∈ rowsOf w j := Finset.mem_filter.2 ⟨Finset.mem_univ i, hw⟩
  have hV : 0 < massOf p (V j) := by have := window_pos' hR hp h i; rwa [window_some hw] at this
  have key : ∀ j', ∑ i ∈ rowsOf w j', n i * (Real.log (massOf p (S i)) - Real.log (massOf p (windowOf V w i))) = ∑ i ∈ rowsOf w j', n i * (Real.log (massOf p (S i)) - Real.log (massOf p (V j'))) :=
    fun j' => Finset.sum_congr rfl fun i hi => by rw [window_some (Finset.mem_filter.1 hi).2]
  rw [logLik, sum_by_window (w := w), ← Finset.add_sum_erase _ _ (Finset.mem_univ j), key j, ← Finset.add_sum_erase _ _ hi] at hc
  have h1 : ∑ i, (if w i = none then n i * (Real.log (massOf p (S i)) - Real.log (massOf p (windowOf V w i))) else 0) ≤ 0 :=
    Finset.sum_nonpos fun i _ => by split_ifs; exacts [row_nonpos hR hp h i, le_rfl]
  have h2 : ∑ j' ∈ Finset.univ.erase j, ∑ i ∈ rowsOf w j', n i * (Real.log (massOf p (S i)) - Real.log (massOf p (windowOf V w i))) ≤ ∑ j' ∈ Finset.univ.erase j, B j' :=
    Finset.sum_le_sum fun j' _ => by rw [key]; exact hB j' p hp h
  have h3 := hb p hp h
  rw [Real.log_div (h i).ne' hV.ne']
  linarith

end Surpyval.NonparametricBoxes

#print axioms Surpyval.NonparametricBoxes.boxes_tops_zero
#print axioms Surpyval.NonparametricBoxes.boxes_tops_ceiling
#print axioms Surpyval.NonparametricBoxes.boxes_ceiling
#print axioms Surpyval.NonparametricBoxes.boxes_near_fit
#print axioms Surpyval.NonparametricBoxes.boxes_all
#print axioms Surpyval.NonparametricBoxes.boxes_best
#print axioms Surpyval.NonparametricBoxes.boxes_ratio
