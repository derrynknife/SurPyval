import SurpyvalProofs.LogisticPeaksZeros
import SurpyvalProofs.LogisticPeaksRows
import SurpyvalProofs.Ridge

/-!
# How many best scales there are at one shape

Theorem 1 of `docs/proofs/logistic_peaks.rst`, for the log-likelihood `ageLik` of the rows of `LogisticPeaksRows.lean`.

`numbers` is the list `V, -c_1, …, -c_J` of the page, with the ages in rising order, and `S` its changes of sign, numbers that are 0 left out (Mathlib's `List.signVariations`). A best `a` at a `b` is a peak of `ℓ(b, ·)`: near it every other `a` is lower. If the numbers are not all 0
the highest points of a level stretch would count as well, but there are none (`best_of_localMax`).
-/

open Real Set Filter Topology

namespace Surpyval.LogisticPeaksOneShape

open LogisticPeaksZeros LogisticPeaksRows

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι]

/-- `V, -c_1, …, -c_J`, the ages in rising order. -/
noncomputable def numbers (W : WholeForm ι) : List ℝ := W.V :: (W.A.sort (· ≤ ·)).map fun y => -W.c y

/-- The first of the numbers that is not 0 is above 0. -/
def FirstAbove (l : List ℝ) : Prop := ∃ x ∈ (l.filter fun x => !decide (x = 0)).head?, 0 < x

/-- The first of the numbers that is not 0 is below 0. -/
def FirstBelow (l : List ℝ) : Prop := ∃ x ∈ (l.filter fun x => !decide (x = 0)).head?, x < 0

/-- The slope of `ℓ(b, a)` in `a`, equation (slope): `V - Σ c m / (m + E)`. -/
noncomputable def slopeA (W : WholeForm ι) (b a : ℝ) : ℝ := W.V - ∑ y ∈ W.A, W.c y * (exp a / (exp a + exp (b * y)))

lemma hasDeriv_soft (t : ℝ) : HasDerivAt soft (exp t / (1 + exp t)) t := ((hasDerivAt_exp t).const_add 1).log (by positivity)

lemma continuous_soft : Continuous soft := continuous_iff_continuousAt.mpr fun t => (hasDeriv_soft t).continuousAt

/-- It is the slope. -/
lemma hasDeriv_val (W : WholeForm ι) (b a : ℝ) : HasDerivAt (fun a => W.val b a) (slopeA W b a) a := by
  have h1 : ∀ y ∈ W.A, HasDerivAt (fun a => W.c y * soft (a - b * y)) (W.c y * (exp a / (exp a + exp (b * y)))) a := fun y _ => by
    have h := ((hasDeriv_soft (a - b * y)).comp a ((hasDerivAt_id a).sub_const (b * y))).const_mul (W.c y)
    refine h.congr_deriv ?_
    rw [exp_sub]; field_simp; ring
  have h2 := ((((hasDerivAt_id a).const_mul W.V).const_add (W.N * log b + ∑ i, W.m i * logGap (b * W.d i) - ∑ i, W.w i * logGap (b * W.e i))).sub_const (b * W.V1)).sub (HasDerivAt.fun_sum h1)
  refine h2.congr_deriv ?_
  simp [slopeA]

/-- The pairs of the numbers with their places, 0 for `V` and `e^(b y)` for the age `y`. -/
noncomputable def pairs (W : WholeForm ι) (b : ℝ) : List (ℝ × ℝ) := (W.V, 0) :: (W.A.sort (· ≤ ·)).map fun y => (-W.c y, exp (b * y))

/-- Those whose number is not 0. -/
noncomputable def live (W : WholeForm ι) (b : ℝ) : List (ℝ × ℝ) := (pairs W b).filter fun x => !decide (x.1 = 0)

lemma tops_live (W : WholeForm ι) (b : ℝ) : tops (live W b) = (numbers W).filter fun x => !decide (x = 0) := by
  have : numbers W = (pairs W b).map Prod.fst := by simp [numbers, pairs, Function.comp_def]
  rw [this, List.filter_map]; rfl

lemma vars_live (W : WholeForm ι) (b : ℝ) : (tops (live W b)).signVariations = (numbers W).signVariations := by
  rw [tops_live, List.signVariations_filter_ne_zero]

lemma live_zero (W : WholeForm ι) (b : ℝ) : NoZero (live W b) := fun x hx => by simpa using (List.mem_filter.mp hx).2

lemma live_rising (W : WholeForm ι) {b : ℝ} (hb : 0 < b) : Rising (live W b) := by
  have h : Rising (pairs W b) := by
    refine ⟨List.pairwise_cons.mpr ⟨?_, ?_⟩, ?_⟩
    · intro x hx
      obtain ⟨y, -, rfl⟩ := List.mem_map.mp hx
      exact exp_pos _
    · refine List.pairwise_map.mpr ?_
      refine (Finset.sortedLT_sort W.A).pairwise.imp fun {x y} h => ?_
      exact exp_lt_exp.mpr (mul_lt_mul_of_pos_left h hb)
    · intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact le_rfl
      · obtain ⟨y, -, rfl⟩ := List.mem_map.mp hx
        exact (exp_pos _).le
  exact ⟨h.1.sublist List.filter_sublist, fun x hx => h.2 x (List.mem_filter.mp hx).1⟩

lemma poleSum_filter (L : List (ℝ × ℝ)) (k : ℕ) (m : ℝ) : poleSum (L.filter fun x => !decide (x.1 = 0)) k m = poleSum L k m := by
  induction L with
  | nil => rfl
  | cons x L ih =>
    by_cases h : x.1 = 0
    · simp only [List.filter_cons, h, decide_true, Bool.not_true, Bool.false_eq_true, ite_false]
      rw [ih]; simp [poleSum, h]
    · simp only [List.filter_cons, h, decide_false, Bool.not_false, ite_true]
      simp only [poleSum, List.map_cons, List.sum_cons] at ih ⊢
      rw [ih]

/-- **Equation (slope)**: the slope is `m h(m)`, `m = e^a`. -/
lemma slope_eq (W : WholeForm ι) (b a : ℝ) : slopeA W b a = exp a * poleSum (live W b) 1 (exp a) := by
  have hs : ∀ f : ℝ → ℝ, ((W.A.sort (· ≤ ·)).map f).sum = ∑ y ∈ W.A, f y := fun f => by
    rw [Finset.sum_eq_multiset_sum, ← Finset.sort_eq (s := W.A) (· ≤ ·), Multiset.map_coe, Multiset.sum_coe]
  rw [live, poleSum_filter, pairs, poleSum, List.map_cons, List.sum_cons, List.map_map, hs]
  have := (exp_pos a).ne'
  simp only [Function.comp_def, pow_one, slopeA, add_zero, mul_add, Finset.mul_sum]
  rw [mul_div_cancel₀ _ this, sub_eq_add_neg, ← Finset.sum_neg_distrib]
  congr 1
  exact Finset.sum_congr rfl fun y _ => by ring

/-- With all numbers 0 the slope is 0 everywhere. -/
lemma slope_zero {W : WholeForm ι} (h : ∀ x ∈ numbers W, x = 0) (b a : ℝ) : slopeA W b a = 0 := by
  have h1 : W.V = 0 := h _ (by simp [numbers])
  have h2 : ∀ y ∈ W.A, W.c y = 0 := fun y hy => neg_eq_zero.mp (h _ (List.mem_cons_of_mem _ (List.mem_map.mpr ⟨y, (Finset.mem_sort _).mpr hy, rfl⟩)))
  rw [slopeA, h1, Finset.sum_eq_zero fun y hy => by rw [h2 y hy, zero_mul], sub_zero]

lemma live_ne {W : WholeForm ι} (h : ¬ ∀ x ∈ numbers W, x = 0) (b : ℝ) : live W b ≠ [] := by
  intro e
  have := tops_live W b
  rw [e] at this
  refine h fun x hx => ?_
  by_contra h0
  have : x ∈ (numbers W).filter fun x => !decide (x = 0) := List.mem_filter.mpr ⟨hx, by simpa using h0⟩
  rw [← tops_live W b, e] at this
  simp [tops] at this

/-- The zeros of the slope, any finite set of them. -/
lemma card_zeros {W : WholeForm ι} {b : ℝ} (hb : 0 < b) (h : ¬ ∀ x ∈ numbers W, x = 0) (T : Finset ℝ) (hT : ∀ a ∈ T, slopeA W b a = 0) : T.card ≤ (numbers W).signVariations := by
  classical
  have h1 := logisticPeaks_zeros (live_ne h b) (live_rising W hb) (live_zero W b) le_rfl (T.image exp) (by
    intro t ht
    obtain ⟨a, -, rfl⟩ := Finset.mem_image.mp ht
    exact exp_pos a)
  rw [vars_live, Finset.sum_image fun x _ y _ h => exp_injective h] at h1
  have h2 : (T.card : ℕ∞) ≤ ∑ a ∈ T, analyticOrderAt (poleSum (live W b) 1) (exp a) := by
    rw [Finset.card_eq_sum_ones, Nat.cast_sum]
    refine Finset.sum_le_sum fun a ha => ?_
    have h3 := hT a ha
    rw [slope_eq] at h3
    have h4 := ((analyticAt_poleSum (live_rising W hb).2 1 (exp_pos a)).analyticOrderAt_ne_zero).mpr ((mul_eq_zero.mp h3).resolve_left (exp_pos a).ne')
    simpa using Order.one_le_iff_pos.mpr (pos_iff_ne_zero.mpr h4)
  exact_mod_cast h2.trans h1

lemma encard_le_of_finset {X : Type*} {s : Set X} {n : ℕ} (h : ∀ T : Finset X, (T : Set X) ⊆ s → T.card ≤ n) : s.encard ≤ n := by
  by_contra hc
  obtain ⟨t, hts, ht⟩ := exists_subset_encard_eq (s := s) (k := (n + 1 : ℕ)) (by
    have := not_le.mp hc
    exact_mod_cast Order.add_one_le_of_lt this)
  have hf : t.Finite := finite_of_encard_eq_coe ht
  have := h hf.toFinset (by simpa using hts)
  rw [hf.encard_eq_coe_toFinset_card] at ht
  have ht : hf.toFinset.card = n + 1 := by exact_mod_cast ht
  omega

/-- A best `a` at `b`: a peak of `ℓ(b, ·)`. -/
def BestA (f : ℝ → ℝ) (a : ℝ) : Prop := IsPeakOf f univ a

lemma BestA.isMax {f : ℝ → ℝ} {a : ℝ} (h : BestA f a) : IsLocalMax f a := by
  filter_upwards [h.2] with y hy
  rcases eq_or_ne y a with rfl | e
  exacts [le_rfl, (hy trivial e).le]

/-- **Between two peaks of one number there is a lowest point**, at which the slope is 0. -/
lemma low_between {f : ℝ → ℝ} (hf : Continuous f) {x y : ℝ} (hx : BestA f x) (hy : BestA f y) (hxy : x < y) : ∃ z, x < z ∧ z < y ∧ IsLocalMin f z := by
  obtain ⟨z, hz, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hxy.le) hf.continuousOn
  have h1 : z ≠ x := by
    rintro rfl
    obtain ⟨u, ⟨hu, huy⟩, huz⟩ := (((hx.2.filter_mono nhdsWithin_le_nhds).and (mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds hxy))).and (self_mem_nhdsWithin (s := Ioi z))).exists
    exact absurd (hu trivial (ne_of_gt huz)) (not_lt.mpr (hmin ⟨le_of_lt huz, le_of_lt huy⟩))
  have h2 : z ≠ y := by
    rintro rfl
    obtain ⟨u, ⟨hu, huy⟩, huz⟩ := (((hy.2.filter_mono nhdsWithin_le_nhds).and (mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds hxy))).and (self_mem_nhdsWithin (s := Iio z))).exists
    exact absurd (hu trivial (ne_of_lt huz)) (not_lt.mpr (hmin ⟨le_of_lt huy, le_of_lt huz⟩))
  have hz' : z ∈ Ioo x y := ⟨lt_of_le_of_ne hz.1 (Ne.symm h1), lt_of_le_of_ne hz.2 h2⟩
  exact ⟨z, hz'.1, hz'.2, by filter_upwards [Ioo_mem_nhds hz'.1 hz'.2] with u hu using hmin ⟨hu.1.le, hu.2.le⟩⟩

lemma not_best_of_min {f : ℝ → ℝ} {z : ℝ} (h : IsLocalMin f z) : ¬ BestA f z := by
  intro hb
  obtain ⟨u, ⟨h1, h2⟩, hu⟩ := (((hb.2.and h).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi z))).exists
  exact absurd (h1 trivial (ne_of_gt hu)) (not_lt.mpr h2)

/-- `k` peaks need `2 k - 1` zeros of the slope. -/
lemma card_best {f f' : ℝ → ℝ} (hf : ∀ a, HasDerivAt f (f' a) a) {S : ℕ} (h : ∀ T : Finset ℝ, (∀ a ∈ T, f' a = 0) → T.card ≤ S) (M : Finset ℝ) (hM : ∀ a ∈ M, BestA f a) : 2 * M.card ≤ S + 1 := by
  classical
  have hc : Continuous f := continuous_iff_continuousAt.mpr fun a => (hf a).continuousAt
  have pick : ∀ x y : ℝ, ∃ z, x ∈ M → y ∈ M → x < y → x < z ∧ z < y ∧ IsLocalMin f z := by
    intro x y
    by_cases hx : x ∈ M ∧ y ∈ M ∧ x < y
    · obtain ⟨z, hz⟩ := low_between hc (hM x hx.1) (hM y hx.2.1) hx.2.2
      exact ⟨z, fun _ _ _ => hz⟩
    · exact ⟨0, fun h1 h2 h3 => absurd ⟨h1, h2, h3⟩ hx⟩
  choose r hr using pick
  set R := ((M ×ˢ M).filter fun q => q.1 < q.2).image fun q => r q.1 q.2 with hR
  have hR0 : ∀ t ∈ R, IsLocalMin f t := by
    intro t ht
    obtain ⟨q, hq, rfl⟩ := Finset.mem_image.mp ht
    obtain ⟨hq, hlt⟩ := Finset.mem_filter.mp hq
    obtain ⟨h1, h2⟩ := Finset.mem_product.mp hq
    exact (hr q.1 q.2 h1 h2 hlt).2.2
  have hc : M.card ≤ R.card + 1 := by
    refine Finset.card_le_of_interleaved fun x hx y hy hxy _ => ?_
    have := hr x y hx hy hxy
    exact ⟨r x y, Finset.mem_image.mpr ⟨(x, y), Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨hx, hy⟩, hxy⟩, rfl⟩, this.1, this.2.1⟩
  have hd : Disjoint M R := Finset.disjoint_left.mpr fun a ha hb => not_best_of_min (hR0 a hb) (hM a ha)
  have := h (M ∪ R) (by
    intro a ha
    rcases Finset.mem_union.mp ha with ha | ha
    · exact (hM a ha).isMax.hasDerivAt_eq_zero (hf a)
    · exact (hR0 a ha).hasDerivAt_eq_zero (hf a))
  rw [Finset.card_union_of_disjoint hd] at this
  omega

/-! ## One change of sign -/

/-- A slope with the sign of a number that falls strictly: up to one point and down again, or one way only. -/
lemma rises_falls {f f' u g : ℝ → ℝ} (hf : ∀ a, HasDerivAt f (f' a) a) (e : ∀ a, f' a = u a * g a) (hu : ∀ a, 0 < u a) (hg : StrictAnti g) (hc : Continuous g) :
    (∃ a, RisesFalls f univ a) ∨ StrictMonoOn f univ ∨ StrictAntiOn f univ := by
  have hfc : Continuous f := continuous_iff_continuousAt.mpr fun a => (hf a).continuousAt
  by_cases h : ∃ a, g a = 0
  · obtain ⟨a, ha⟩ := h
    refine Or.inl ⟨a, trivial, ?_, ?_⟩
    · rw [univ_inter]
      refine strictMonoOn_of_deriv_pos (convex_Iic a) hfc.continuousOn fun x hx => ?_
      rw [interior_Iic] at hx
      rw [(hf x).deriv, e]; exact mul_pos (hu x) (ha ▸ hg hx)
    · rw [univ_inter]
      refine strictAntiOn_of_deriv_neg (convex_Ici a) hfc.continuousOn fun x hx => ?_
      rw [interior_Ici] at hx
      rw [(hf x).deriv, e]; exact mul_neg_of_pos_of_neg (hu x) (ha ▸ hg hx)
  · push Not at h
    right
    by_cases h0 : ∀ a, 0 < g a
    · exact Or.inl ((strictMono_of_deriv_pos fun x => by rw [(hf x).deriv, e]; exact mul_pos (hu x) (h0 x)).strictMonoOn _)
    · push Not at h0
      obtain ⟨x, hx⟩ := h0
      refine Or.inr ((strictAnti_of_deriv_neg fun y => ?_).strictAntiOn _)
      rw [(hf y).deriv, e]
      refine mul_neg_of_pos_of_neg (hu y) (lt_of_not_ge fun hy => ?_)
      obtain ⟨z, hz⟩ := mem_range_of_exists_le_of_exists_ge hc ⟨x, hx⟩ ⟨y, hy⟩
      exact h z hz

/-- With a number that rises strictly there is no peak. -/
lemma no_best {f f' u g : ℝ → ℝ} (hf : ∀ a, HasDerivAt f (f' a) a) (e : ∀ a, f' a = u a * g a) (hu : ∀ a, 0 < u a) (hg : StrictMono g) (a : ℝ) : ¬ BestA f a := by
  intro h
  have h0 : g a = 0 := by
    have := h.isMax.hasDerivAt_eq_zero (hf a)
    rw [e] at this; exact (mul_eq_zero.mp this).resolve_left (hu a).ne'
  have hm : StrictMonoOn f (Ici a) := by
    refine strictMonoOn_of_deriv_pos (convex_Ici a) (fun x _ => (hf x).continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Ici] at hx
    rw [(hf x).deriv, e]; exact mul_pos (hu x) (h0 ▸ hg hx)
  obtain ⟨y, hy, hya⟩ := ((h.2.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi a))).exists
  exact lt_asymm (hy trivial (ne_of_gt hya)) (hm self_mem_Ici (le_of_lt hya) hya)

/-- With one change of sign there is a `c > 0` with `(m + c) h(m)` strictly falling, or rising, as the first of the numbers is above 0 or below. -/
lemma turned_slope {W : WholeForm ι} {b : ℝ} (hb : 0 < b) (hS : (numbers W).signVariations = 1) :
    ∃ c, 0 < c ∧ (∀ a, slopeA W b a = exp a / (exp a + c) * ((exp a + c) * poleSum (live W b) 1 (exp a))) ∧ Continuous (fun a => (exp a + c) * poleSum (live W b) 1 (exp a)) ∧
      (FirstAbove (numbers W) → StrictAnti fun a => (exp a + c) * poleSum (live W b) 1 (exp a)) ∧ (FirstBelow (numbers W) → StrictMono fun a => (exp a + c) * poleSum (live W b) 1 (exp a)) := by
  have hq := slope_eq W b
  have hr := live_rising W hb
  have hz := live_zero W b
  have ht := tops_live W b
  have hs := (vars_live W b).trans hS
  generalize live W b = L at hq hr hz ht hs ⊢
  obtain _ | ⟨x, L⟩ := L
  · simp [tops] at hs
  obtain ⟨c, hc, h1, h2⟩ := exists_turn hr.1 hz hs
  have hc0 : 0 < c := (hr.2 x (by simp)).trans_lt hc
  have hd : ∀ m, 0 < m → HasDerivAt (fun m => (m + c) * poleSum (x :: L) 1 m) (poleSum (turned c (x :: L)) 2 m) m := fun m hm => by simpa using hasDeriv_turned hr.2 c 0 hm
  have hL : ∀ y ∈ turned c (x :: L), 0 ≤ y.2 := by
    intro y hy
    obtain ⟨z, hz', rfl⟩ := List.mem_map.mp hy
    exact hr.2 z hz'
  have hcont : ContinuousOn (fun m => (m + c) * poleSum (x :: L) 1 m) (Ioi 0) := fun m hm => (hd m hm).continuousAt.continuousWithinAt
  have hhead : ((numbers W).filter fun x => !decide (x = 0)).head? = some x.1 := by rw [← ht]; rfl
  refine ⟨c, hc0, fun a => ?_, ?_, fun hF => ?_, fun hF => ?_⟩
  · have := exp_pos a
    rw [hq]; field_simp
  · exact hcont.comp_continuous continuous_exp fun a => exp_pos a
  · obtain ⟨t, ht', h0⟩ := hF
    rw [hhead, Option.mem_def, Option.some_inj] at ht'
    subst ht'
    have hanti : StrictAntiOn (fun m => (m + c) * poleSum (x :: L) 1 m) (Ioi 0) := by
      refine strictAntiOn_of_deriv_neg (convex_Ioi 0) hcont fun m hm => ?_
      rw [interior_Ioi] at hm
      rw [(hd m hm).deriv]
      exact poleSum_neg hL (by simp [turned]) (tops_neg h1 (mul_neg_of_pos_of_neg h0 (by linarith)) h2) 2 hm
    exact fun a a' h => hanti (exp_pos a) (exp_pos a') (exp_lt_exp.mpr h)
  · obtain ⟨t, ht', h0⟩ := hF
    rw [hhead, Option.mem_def, Option.some_inj] at ht'
    subst ht'
    have hmono : StrictMonoOn (fun m => (m + c) * poleSum (x :: L) 1 m) (Ioi 0) := by
      refine strictMonoOn_of_deriv_pos (convex_Ioi 0) hcont fun m hm => ?_
      rw [interior_Ioi] at hm
      rw [(hd m hm).deriv]
      exact poleSum_pos hL (by simp [turned]) (tops_pos h1 (mul_pos_of_neg_of_neg h0 (by linarith)) h2) 2 hm
    exact fun a a' h => hmono (exp_pos a) (exp_pos a') (exp_lt_exp.mpr h)

/-! ## The theorem, for the rows -/

variable {D : ι → AgeRow}

lemma hasDeriv_ageLik (hD : ∀ i, (D i).Legal) {b : ℝ} (hb : 0 < b) (a : ℝ) : HasDerivAt (ageLik D b) (slopeA (wholeOf D) b a) a := by
  have : ageLik D b = fun a => (wholeOf D).val b a := funext fun a => ageLik_eq hD hb a
  rw [this]; exact hasDeriv_val _ b a

/-- **Theorem 1 (a)** of logistic_peaks.rst, the zeros. Let `S` be the changes of sign in `V, -c_1, …, -c_J`, numbers that are 0 left out. At every `b > 0` the log-likelihood has a slope in `a`; if the numbers are not all 0, it is 0 at no more than `S` values of `a`, and otherwise it is 0 at every `a`. -/
theorem logisticPeaks_slope_zeros (hD : ∀ i, (D i).Legal) {b : ℝ} (hb : 0 < b) :
    (∀ a, HasDerivAt (ageLik D b) (slopeA (wholeOf D) b a) a) ∧
      (if ∀ x ∈ numbers (wholeOf D), x = 0 then ∀ a, slopeA (wholeOf D) b a = 0 else {a | slopeA (wholeOf D) b a = 0}.encard ≤ (numbers (wholeOf D)).signVariations) := by
  refine ⟨hasDeriv_ageLik hD hb, ?_⟩
  split_ifs with h
  · exact slope_zero h b
  · exact encard_le_of_finset fun T hT => card_zeros hb h T hT

/-- **Theorem 1 (a)** of logistic_peaks.rst, the best scales. At every `b > 0` there are at most `(S + 1) / 2` best `a`. -/
theorem logisticPeaks_best_count (hD : ∀ i, (D i).Legal) {b : ℝ} (hb : 0 < b) : 2 * {a | BestA (ageLik D b) a}.encard ≤ (numbers (wholeOf D)).signVariations + 1 := by
  have hf := hasDeriv_ageLik hD hb
  by_cases h : ∀ x ∈ numbers (wholeOf D), x = 0
  · have : {a | BestA (ageLik D b) a} = ∅ := by
      refine eq_empty_of_forall_notMem fun a ha => ?_
      have hc : ∀ y, ageLik D b y = ageLik D b a := fun y => is_const_of_deriv_eq_zero (fun x => (hf x).differentiableAt) (fun x => by rw [(hf x).deriv, slope_zero h]) y a
      exact not_best_of_min (Eventually.of_forall fun y => (hc y).ge) ha
    simp [this]
  · have h1 : {a | BestA (ageLik D b) a}.encard ≤ (((numbers (wholeOf D)).signVariations + 1) / 2 : ℕ) := encard_le_of_finset fun M hM => by
      have := card_best hf (fun T hT => card_zeros hb h T hT) M hM
      omega
    calc 2 * {a | BestA (ageLik D b) a}.encard ≤ 2 * (((numbers (wholeOf D)).signVariations + 1) / 2 : ℕ) := by gcongr
      _ ≤ (numbers (wholeOf D)).signVariations + 1 := by
        have : 2 * (((numbers (wholeOf D)).signVariations + 1) / 2) ≤ (numbers (wholeOf D)).signVariations + 1 := by omega
        exact_mod_cast this

/-- If the numbers are not all 0, a point that no `a` near it is above is a best `a`: every other one near it is below. -/
theorem logisticPeaks_best_of_localMax (hD : ∀ i, (D i).Legal) {b : ℝ} (hb : 0 < b) (h : ¬ ∀ x ∈ numbers (wholeOf D), x = 0) {a : ℝ} (hm : IsLocalMax (ageLik D b) a) : BestA (ageLik D b) a := by
  have hf := hasDeriv_ageLik hD hb
  have hfin : {a | slopeA (wholeOf D) b a = 0}.Finite := by
    refine finite_of_encard_le_coe (k := (numbers (wholeOf D)).signVariations) ?_
    exact encard_le_of_finset fun T hT => card_zeros hb h T hT
  have h1 : ∀ᶠ y in 𝓝 a, y ∉ {a | slopeA (wholeOf D) b a = 0} \ {a} := (hfin.subset sdiff_subset).isClosed.isOpen_compl.mem_nhds (by simp)
  obtain ⟨δ, hδ, hball⟩ := Metric.eventually_nhds_iff_ball.mp (h1.and hm)
  refine ⟨trivial, ?_⟩
  filter_upwards [Metric.ball_mem_nhds a hδ] with y hy _ hne
  refine lt_of_le_of_ne (hball y hy).2 fun e => ?_
  have hcv : Convex ℝ (Metric.ball a δ) := convex_ball a δ
  have key : ∀ u v, u < v → u ∈ Metric.ball a δ → v ∈ Metric.ball a δ → ageLik D b u = ageLik D b v → (∀ z, u < z → z < v → z ≠ a) → False := by
    intro u v huv hu hv e hz
    obtain ⟨z, hz1, hz2⟩ := exists_hasDerivAt_eq_zero huv (fun x _ => (hf x).continuousAt.continuousWithinAt) e fun x _ => hf x
    exact (hball z (hcv.ordConnected.out hu hv ⟨hz1.1.le, hz1.2.le⟩)).1 ⟨hz2, hz z hz1.1 hz1.2⟩
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · exact key y a hlt hy (Metric.mem_ball_self hδ) e fun z _ hz => hz.ne
  · exact key a y hgt (Metric.mem_ball_self hδ) hy e.symm fun z hz _ => hz.ne'

/-- **Theorem 1 (b)** of logistic_peaks.rst. With one change of sign, and the numbers first above 0 and then below, there is at each `b > 0` one best `a`, up to which the log-likelihood rises strictly and after which it falls strictly, or it is strictly monotone in `a`. This is the
hypothesis (H) of counting_peaks.rst. -/
theorem logisticPeaks_ridge (hD : ∀ i, (D i).Legal) (hS : (numbers (wholeOf D)).signVariations = 1) (hF : FirstAbove (numbers (wholeOf D))) : HasRidge (ageLik D) (Ioi 0) univ := by
  intro b hb
  obtain ⟨c, hc, h1, h2, h3, -⟩ := turned_slope hb hS
  exact rises_falls (hasDeriv_ageLik hD hb) h1 (fun a => by positivity) (h3 hF) h2

lemma continuousOn_logGap {d : ℝ} (hd : 0 < d) : ContinuousOn (fun q : ℝ × ℝ => logGap (q.1 * d)) (Ioi 0 ×ˢ univ) := by
  have h0 : ContinuousOn (fun q : ℝ × ℝ => 1 - exp (-(q.1 * d))) (Ioi 0 ×ˢ univ) := Continuous.continuousOn (by fun_prop)
  refine h0.log fun q hq => ?_
  have h1 : 0 < q.1 * d := mul_pos hq.1 hd
  have : exp (-(q.1 * d)) < 1 := exp_lt_one_iff.mpr (by linarith)
  exact (sub_pos.mpr this).ne'

lemma continuousOn_val {W : WholeForm ι} (hd : ∀ i, 0 < W.d i) (he : ∀ i, 0 < W.e i) : ContinuousOn (fun q : ℝ × ℝ => W.val q.1 q.2) (Ioi 0 ×ˢ univ) := by
  have h1 : ContinuousOn (fun q : ℝ × ℝ => W.N * log q.1) (Ioi 0 ×ˢ univ) := continuousOn_const.mul (continuousOn_fst.log fun q hq => ne_of_gt hq.1)
  have h2 : ContinuousOn (fun q : ℝ × ℝ => ∑ i, W.m i * logGap (q.1 * W.d i)) (Ioi 0 ×ˢ univ) := continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (continuousOn_logGap (hd i))
  have h3 : ContinuousOn (fun q : ℝ × ℝ => ∑ i, W.w i * logGap (q.1 * W.e i)) (Ioi 0 ×ˢ univ) := continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (continuousOn_logGap (he i))
  have h4 : ContinuousOn (fun q : ℝ × ℝ => ∑ y ∈ W.A, W.c y * soft (q.2 - q.1 * y)) (Ioi 0 ×ˢ univ) := by
    refine continuousOn_finsetSum _ fun y _ => continuousOn_const.mul (Continuous.continuousOn ?_)
    exact continuous_soft.comp (g := soft) (f := fun q : ℝ × ℝ => q.2 - q.1 * y) (by fun_prop)
  have h5 : ContinuousOn (fun q : ℝ × ℝ => W.V * q.2) (Ioi 0 ×ˢ univ) := continuousOn_const.mul continuousOn_snd
  have h6 : ContinuousOn (fun q : ℝ × ℝ => q.1 * W.V1) (Ioi 0 ×ˢ univ) := continuousOn_fst.mul continuousOn_const
  exact ((((h1.add h2).sub h3).add h5).sub h6).sub h4

lemma continuousOn_ageLik (hD : ∀ i, (D i).Legal) : ContinuousOn (fun q : ℝ × ℝ => ageLik D q.1 q.2) (Ioi 0 ×ˢ univ) :=
  (continuousOn_val (wholeOf_fair hD).d (wholeOf_fair hD).e).congr fun q hq => ageLik_eq hD hq.1 q.2

/-- **So all peaks are on one curve**, by Theorem 1 of counting_peaks.rst: `(b, a)` is a peak of the log-likelihood if and only if `a` is the best at `b` and `b` is a peak of the curve of the highest values. -/
theorem logisticPeaks_one_curve (hD : ∀ i, (D i).Legal) (hS : (numbers (wholeOf D)).signVariations = 1) (hF : FirstAbove (numbers (wholeOf D))) {b a : ℝ} :
    IsPeakOf (fun q : ℝ × ℝ => ageLik D q.1 q.2) (Ioi 0 ×ˢ univ) (b, a) ↔
      b ∈ ridgeSet (ageLik D) (Ioi 0) univ ∧ a = bestAt (ageLik D) univ b ∧ IsPeakOf (curve (ageLik D) univ) (ridgeSet (ageLik D) (Ioi 0) univ) b :=
  isPeak_iff isOpen_Ioi isOpen_univ (continuousOn_ageLik hD) (logisticPeaks_ridge hD hS hF)

/-- At a peak of the log-likelihood `a` is a best one at its `b`. -/
lemma best_of_peak {f : ℝ → ℝ → ℝ} {b a : ℝ} (h : IsPeakOf (fun q : ℝ × ℝ => f q.1 q.2) (Ioi 0 ×ˢ univ) (b, a)) : BestA (f b) a := by
  refine ⟨trivial, ?_⟩
  have h1 : Tendsto (fun a' : ℝ => (b, a')) (𝓝 a) (𝓝 (b, a)) := Continuous.tendsto (by fun_prop) a
  filter_upwards [h1.eventually h.2] with y hy _ hne
  exact hy ⟨h.1.1, trivial⟩ fun e => hne (congrArg Prod.snd e)

/-- **Theorem 1 (c)** of logistic_peaks.rst. With no change of sign, or with one and the numbers first below 0, the log-likelihood has no peak; there is not even a best `a` at any `b > 0`. -/
theorem logisticPeaks_no_peak (hD : ∀ i, (D i).Legal) (hS : (numbers (wholeOf D)).signVariations = 0 ∨ (numbers (wholeOf D)).signVariations = 1 ∧ FirstBelow (numbers (wholeOf D))) :
    (∀ b, 0 < b → ∀ a, ¬ BestA (ageLik D b) a) ∧ ∀ q, ¬ IsPeakOf (fun q : ℝ × ℝ => ageLik D q.1 q.2) (Ioi 0 ×ˢ univ) q := by
  have h : ∀ b, 0 < b → ∀ a, ¬ BestA (ageLik D b) a := by
    intro b hb a ha
    rcases hS with hS | ⟨hS, hF⟩
    · have h1 := logisticPeaks_best_count hD hb
      rw [hS] at h1
      have h2 : (1 : ℕ∞) ≤ {a | BestA (ageLik D b) a}.encard := by
        rw [← encard_singleton a]; exact encard_le_encard (by simpa using ha)
      have h3 : (2 : ℕ∞) ≤ 1 := by
        calc (2 : ℕ∞) = 2 * 1 := by norm_num
          _ ≤ 2 * {a | BestA (ageLik D b) a}.encard := by gcongr
          _ ≤ _ := h1
          _ = 1 := by norm_num
      exact absurd h3 (by decide)
    · obtain ⟨c, hc, h1, -, -, h4⟩ := turned_slope hb hS
      exact no_best (hasDeriv_ageLik hD hb) h1 (fun a => by positivity) (h4 hF) a ha
  exact ⟨h, fun q hq => h q.1 hq.1.1 q.2 (best_of_peak hq)⟩

/-- **Theorem 3 (a)** of logistic_peaks.rst. At a peak of the log-likelihood the slope in `a` is 0. -/
theorem logisticPeaks_peak_slope (hD : ∀ i, (D i).Legal) {b a : ℝ} (h : IsPeakOf (fun q : ℝ × ℝ => ageLik D q.1 q.2) (Ioi 0 ×ˢ univ) (b, a)) : slopeA (wholeOf D) b a = 0 :=
  (best_of_peak h).isMax.hasDerivAt_eq_zero (hasDeriv_ageLik hD h.1.1 a)

end Surpyval.LogisticPeaksOneShape

#print axioms Surpyval.LogisticPeaksOneShape.logisticPeaks_slope_zeros
#print axioms Surpyval.LogisticPeaksOneShape.logisticPeaks_best_count
#print axioms Surpyval.LogisticPeaksOneShape.logisticPeaks_best_of_localMax
#print axioms Surpyval.LogisticPeaksOneShape.logisticPeaks_ridge
#print axioms Surpyval.LogisticPeaksOneShape.logisticPeaks_one_curve
#print axioms Surpyval.LogisticPeaksOneShape.logisticPeaks_no_peak
#print axioms Surpyval.LogisticPeaksOneShape.logisticPeaks_peak_slope
