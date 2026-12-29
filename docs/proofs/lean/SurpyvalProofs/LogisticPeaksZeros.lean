import Mathlib

/-!
# Zeros and changes of sign

Lemma 1 of `docs/proofs/logistic_peaks.rst`: a sum of `g / (m + e) ^ k` has on `m > 0` no more zeros, each counted as often as it is one, than the numbers `g`, in the order of the `e`, have changes of sign.

A sum is given by the list of its pairs `(g, e)`, with rising `e`. The changes of sign are Mathlib's `List.signVariations`, which leaves out the numbers that are 0. How often `m` is a zero is Mathlib's `analyticOrderAt`: the number of derivatives, the function itself among
them, that are 0 at `m` before the first that is not (and `⊤` for a function that is 0 all around `m`).
-/

open Set Filter Topology

namespace Surpyval.LogisticPeaksZeros

/-- `h_k(m)`: the sum of `g / (m + e) ^ k` over the pairs `(g, e)`. -/
noncomputable def poleSum (L : List (ℝ × ℝ)) (k : ℕ) (m : ℝ) : ℝ := (L.map fun x => x.1 / (m + x.2) ^ k).sum

/-- The pairs with `g (e - c)` for `g`. -/
def turned (c : ℝ) (L : List (ℝ × ℝ)) : List (ℝ × ℝ) := L.map fun x => (x.1 * (x.2 - c), x.2)

/-- The numbers `g` in their order. -/
def tops (L : List (ℝ × ℝ)) : List ℝ := L.map Prod.fst

/-- The `e` rise, and are 0 or more. -/
def Rising (L : List (ℝ × ℝ)) : Prop := L.Pairwise (fun x y => x.2 < y.2) ∧ ∀ x ∈ L, 0 ≤ x.2

/-- No `g` is 0. -/
def NoZero (L : List (ℝ × ℝ)) : Prop := ∀ x ∈ L, x.1 ≠ 0

/-- Numbers without a change of sign, none of them 0, that begin above 0, are all above 0. -/
lemma tops_pos {x : ℝ × ℝ} {L : List (ℝ × ℝ)} (h : NoZero (x :: L)) (hx : 0 < x.1) (hs : (tops (x :: L)).signVariations = 0) : ∀ y ∈ x :: L, 0 < y.1 := by
  induction L generalizing x with
  | nil => simpa using hx
  | cons y L ih =>
    have hy : y.1 ≠ 0 := h y (by simp)
    simp only [tops, List.map_cons] at hs ih
    rw [List.signVariations_cons_cons_of_ne_zero _ hx.ne' hy] at hs
    split_ifs at hs with e
    · have hy' : 0 < y.1 := by rw [sign_pos hx] at e; exact sign_eq_one_iff.mp e.symm
      have := ih (x := y) (fun z hz => h z (List.mem_cons_of_mem _ hz)) hy' (by simpa using hs)
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hz
      · exact hx
      · exact this z hz

/-- The same below 0. -/
lemma tops_neg {x : ℝ × ℝ} {L : List (ℝ × ℝ)} (h : NoZero (x :: L)) (hx : x.1 < 0) (hs : (tops (x :: L)).signVariations = 0) : ∀ y ∈ x :: L, y.1 < 0 := by
  have h1 := tops_pos (x := (-x.1, x.2)) (L := L.map fun y => (-y.1, y.2)) (by
    intro y hy
    simp only [List.mem_cons, List.mem_map] at hy
    rcases hy with rfl | ⟨z, hz, rfl⟩
    · exact neg_ne_zero.mpr hx.ne
    · exact neg_ne_zero.mpr (h z (List.mem_cons_of_mem _ hz))) (by simpa using hx) (by
      rw [← hs, ← List.signVariations_map_of_sign_eq_neg (f := fun t : ℝ => -t) (fun t => Left.sign_neg t) (tops (x :: L))]
      simp [tops, Function.comp_def])
  intro y hy
  have := h1 (-y.1, y.2) (by
    rcases List.mem_cons.mp hy with rfl | hy
    · simp
    · exact List.mem_cons_of_mem _ (List.mem_map.mpr ⟨y, hy, rfl⟩))
  simpa using this

/-- **Between two that differ in sign there is a `c`, after the first `e`, such that `g (e - c)` have one change of sign fewer.** -/
lemma exists_turn {x : ℝ × ℝ} {L : List (ℝ × ℝ)} (hr : (x :: L).Pairwise (fun x y => x.2 < y.2)) (h : NoZero (x :: L)) {S : ℕ} (hs : (tops (x :: L)).signVariations = S + 1) :
    ∃ c, x.2 < c ∧ NoZero (turned c (x :: L)) ∧ (tops (turned c (x :: L))).signVariations = S := by
  induction L generalizing x with
  | nil => simp [tops] at hs
  | cons y L ih =>
    have hx : x.1 ≠ 0 := h x (by simp)
    have hy : y.1 ≠ 0 := h y (by simp)
    have hxy : x.2 < y.2 := (List.pairwise_cons.mp hr).1 y (by simp)
    have hr' := (List.pairwise_cons.mp hr).2
    have h' : NoZero (y :: L) := fun z hz => h z (List.mem_cons_of_mem _ hz)
    simp only [tops, turned, List.map_cons, List.map_map] at hs ih ⊢
    rw [List.signVariations_cons_cons_of_ne_zero _ hx hy] at hs
    split_ifs at hs with e
    · obtain ⟨c, hc, h1, h2⟩ := ih hr' h' (by simpa using hs)
      refine ⟨c, hxy.trans hc, ?_, ?_⟩
      · intro z hz
        rcases List.mem_cons.mp hz with rfl | hz
        · exact mul_ne_zero hx (by linarith)
        · exact h1 z hz
      · rw [List.signVariations_cons_cons_of_ne_zero _ (mul_ne_zero hx (by linarith)) (mul_ne_zero hy (by linarith)), h2, ite_eq_left, add_zero]
        rw [sign_mul, sign_mul, e, sign_neg (by linarith : x.2 - c < 0), sign_neg (by linarith : y.2 - c < 0)]
    · refine ⟨(x.2 + y.2) / 2, by linarith, ?_, ?_⟩
      · intro z hz
        have key : ∀ w ∈ y :: L, w.1 * (w.2 - (x.2 + y.2) / 2) ≠ 0 := by
          intro w hw
          refine mul_ne_zero (h' w hw) ?_
          rcases List.mem_cons.mp hw with rfl | hw
          · linarith
          · have := (List.pairwise_cons.mp hr').1 w hw; linarith
        rcases List.mem_cons.mp hz with rfl | hz
        · exact mul_ne_zero hx (by linarith)
        · obtain ⟨w, hw, rfl⟩ := List.mem_map.mp (by simpa using hz : z ∈ (y :: L).map fun x' => (x'.1 * (x'.2 - (x.2 + y.2) / 2), x'.2))
          exact key w hw
      · rw [List.signVariations_cons_cons_of_ne_zero _ (mul_ne_zero hx (by linarith)) (mul_ne_zero hy (by linarith)), ite_eq_left, add_zero]
        · have : (y.1 * (y.2 - (x.2 + y.2) / 2)) :: L.map (Prod.fst ∘ fun x' : ℝ × ℝ => (x'.1 * (x'.2 - (x.2 + y.2) / 2), x'.2)) = (y :: L).map fun w => w.1 * (w.2 - (x.2 + y.2) / 2) := by simp [Function.comp_def]
          rw [this]
          have h3 : (y.1 :: L.map Prod.fst).signVariations = S := by omega
          rw [← h3, show y.1 :: L.map Prod.fst = (y :: L).map Prod.fst from rfl]
          refine List.signVariations_congr ?_
          rw [List.map_map, List.map_map]
          refine List.map_congr_left fun w hw => ?_
          have hw' : 0 < w.2 - (x.2 + y.2) / 2 := by
            rcases List.mem_cons.mp hw with rfl | hw
            · linarith
            · have := (List.pairwise_cons.mp hr').1 w hw; linarith
          simp [sign_mul, sign_pos hw']
        · rw [sign_mul, sign_mul, sign_neg (by linarith : x.2 - (x.2 + y.2) / 2 < 0), sign_pos (by linarith : 0 < y.2 - (x.2 + y.2) / 2)]
          rcases lt_or_gt_of_ne hx with a | a <;> rcases lt_or_gt_of_ne hy with b | b <;> simp [sign_neg, sign_pos, a, b] at e ⊢

/-- The sum is analytic on `m > 0`. -/
lemma analyticAt_poleSum {L : List (ℝ × ℝ)} (hL : ∀ x ∈ L, 0 ≤ x.2) (k : ℕ) {m : ℝ} (hm : 0 < m) : AnalyticAt ℝ (poleSum L k) m := by
  induction L with
  | nil => exact (analyticAt_const : AnalyticAt ℝ (fun _ : ℝ => (0 : ℝ)) m).congr (Eventually.of_forall fun t => by simp [poleSum])
  | cons x L ih =>
    have e : poleSum (x :: L) k = fun m => x.1 / (m + x.2) ^ k + poleSum L k m := by funext m; simp [poleSum]
    rw [e]
    have := hL x (by simp)
    exact ((analyticAt_const).div ((analyticAt_id.add analyticAt_const).pow k) (pow_ne_zero _ (by change m + x.2 ≠ 0; linarith))).add (ih fun y hy => hL y (List.mem_cons_of_mem _ hy))

/-- **The slope of `(m + c) ^ k h_k(m)`** is `k (m + c) ^ (k - 1)` times the sum of `g (e - c) / (m + e) ^ (k + 1)`. -/
lemma hasDeriv_turned {L : List (ℝ × ℝ)} (hL : ∀ x ∈ L, 0 ≤ x.2) (c : ℝ) (k : ℕ) {m : ℝ} (hm : 0 < m) :
    HasDerivAt (fun m => (m + c) ^ (k + 1) * poleSum L (k + 1) m) ((k + 1) * (m + c) ^ k * poleSum (turned c L) (k + 2) m) m := by
  induction L with
  | nil => simpa [poleSum, turned] using hasDerivAt_const m (0 : ℝ)
  | cons x L ih =>
    have e : (fun m => (m + c) ^ (k + 1) * poleSum (x :: L) (k + 1) m) = fun m => (m + c) ^ (k + 1) * (x.1 / (m + x.2) ^ (k + 1)) + (m + c) ^ (k + 1) * poleSum L (k + 1) m := by
      funext m; simp [poleSum]; ring
    have hx := hL x (by simp)
    have hp : (m + x.2) ≠ 0 := by linarith
    have h1 : HasDerivAt (fun m => (m + c) ^ (k + 1)) ((k + 1) * (m + c) ^ k) m := by
      have := ((hasDerivAt_id m).add_const c).pow (k + 1)
      refine this.congr_deriv ?_
      simp
    have h2 : HasDerivAt (fun m => (m + x.2) ^ (k + 1)) ((k + 1) * (m + x.2) ^ k) m := by
      have := ((hasDerivAt_id m).add_const x.2).pow (k + 1)
      refine this.congr_deriv ?_
      simp
    have h3 := h1.mul ((hasDerivAt_const m x.1).div h2 (pow_ne_zero _ hp))
    rw [e]
    refine (h3.add (ih fun y hy => hL y (List.mem_cons_of_mem _ hy))).congr_deriv ?_
    have : poleSum (turned c (x :: L)) (k + 2) m = x.1 * (x.2 - c) / (m + x.2) ^ (k + 2) + poleSum (turned c L) (k + 2) m := by simp [poleSum, turned]
    rw [this]
    have e1 : ∀ n : ℕ, (m + x.2) ^ n ≠ 0 := fun n => pow_ne_zero _ hp
    simp only [Pi.div_apply]
    field_simp
    ring

/-- **Rolle's theorem, counted.** If the slope of `f` has on `m > 0` at most `S` zeros, each as often as it is one, `f` has at most `S + 1`. -/
lemma order_le_of_deriv {f : ℝ → ℝ} (hf : ∀ m, 0 < m → AnalyticAt ℝ f m) {S : ℕ} (h : ∀ T : Finset ℝ, (∀ t ∈ T, 0 < t) → ∑ t ∈ T, analyticOrderAt (deriv f) t ≤ S) (T : Finset ℝ) (hT : ∀ t ∈ T, 0 < t) :
    ∑ t ∈ T, analyticOrderAt f t ≤ S + 1 := by
  classical
  -- the points that are no zeros add nothing
  have e0 : ∑ t ∈ T, analyticOrderAt f t = ∑ t ∈ T.filter (fun t => f t = 0), analyticOrderAt f t := by
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun t ht => ?_
    split_ifs with e
    · rfl
    · exact (hf t (hT t ht)).analyticOrderAt_eq_zero.mpr e
  rw [e0]
  set Z := T.filter fun t => f t = 0 with hZ
  have hZ0 : ∀ t ∈ Z, 0 < t ∧ f t = 0 := fun t ht => ⟨hT t (Finset.mem_filter.mp ht).1, (Finset.mem_filter.mp ht).2⟩
  -- a zero of the slope between any two of them
  have roll : ∀ x y : ℝ, ∃ z, x ∈ Z → y ∈ Z → x < y → x < z ∧ z < y ∧ deriv f z = 0 := by
    intro x y
    by_cases hx : x ∈ Z
    · by_cases hy : y ∈ Z
      · by_cases hxy : x < y
        · obtain ⟨z, hz, h0⟩ := exists_deriv_eq_zero hxy (fun t ht => (hf t ((hZ0 x hx).1.trans_le ht.1)).continuousAt.continuousWithinAt) ((hZ0 x hx).2.trans (hZ0 y hy).2.symm)
          exact ⟨z, fun _ _ _ => ⟨hz.1, hz.2, h0⟩⟩
        · exact ⟨0, fun _ _ h => absurd h hxy⟩
      · exact ⟨0, fun _ h => absurd h hy⟩
    · exact ⟨0, fun h => absurd h hx⟩
  choose r hr using roll
  set R := ((Z ×ˢ Z).filter fun q => q.1 < q.2).image fun q => r q.1 q.2 with hR
  have hR0 : ∀ t ∈ R, 0 < t ∧ deriv f t = 0 := by
    intro t ht
    obtain ⟨q, hq, rfl⟩ := Finset.mem_image.mp ht
    obtain ⟨hq, hlt⟩ := Finset.mem_filter.mp hq
    obtain ⟨h1, h2⟩ := Finset.mem_product.mp hq
    have := hr q.1 q.2 h1 h2 hlt
    exact ⟨(hZ0 _ h1).1.trans this.1, this.2.2⟩
  have hc : Z.card ≤ (R \ Z).card + 1 := by
    refine Finset.card_le_sdiff_of_interleaved fun x hx y hy hxy _ => ?_
    have := hr x y hx hy hxy
    exact ⟨r x y, Finset.mem_image.mpr ⟨(x, y), Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨hx, hy⟩, hxy⟩, rfl⟩, this.1, this.2.1⟩
  have h1 : ∑ t ∈ Z, analyticOrderAt f t = ∑ t ∈ Z, analyticOrderAt (deriv f) t + Z.card := by
    rw [Finset.card_eq_sum_ones, Nat.cast_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t ht => ?_
    have := (hf t (hZ0 t ht).1).analyticOrderAt_deriv_add_one
    rw [(hZ0 t ht).2] at this
    simpa using this.symm
  have h2 : ((R \ Z).card : ℕ∞) ≤ ∑ t ∈ R \ Z, analyticOrderAt (deriv f) t := by
    rw [Finset.card_eq_sum_ones, Nat.cast_sum]
    refine Finset.sum_le_sum fun t ht => ?_
    have := hR0 t (Finset.mem_sdiff.mp ht).1
    have h3 : analyticOrderAt (deriv f) t ≠ 0 := ((hf t this.1).deriv.analyticOrderAt_ne_zero).mpr this.2
    simpa using Order.one_le_iff_pos.mpr (pos_iff_ne_zero.mpr h3)
  have h4 := h (Z ∪ R \ Z) (by
    intro t ht
    rcases Finset.mem_union.mp ht with ht | ht
    · exact (hZ0 t ht).1
    · exact (hR0 t (Finset.mem_sdiff.mp ht).1).1)
  rw [Finset.sum_union Finset.disjoint_sdiff] at h4
  calc ∑ t ∈ Z, analyticOrderAt f t = ∑ t ∈ Z, analyticOrderAt (deriv f) t + Z.card := h1
    _ ≤ ∑ t ∈ Z, analyticOrderAt (deriv f) t + ((R \ Z).card + 1) := by gcongr; exact_mod_cast hc
    _ ≤ ∑ t ∈ Z, analyticOrderAt (deriv f) t + (∑ t ∈ R \ Z, analyticOrderAt (deriv f) t + 1) := by gcongr
    _ ≤ S + 1 := by rw [← add_assoc]; gcongr

/-- A sum with all `g` above 0 is above 0. -/
lemma poleSum_pos {L : List (ℝ × ℝ)} (hL : ∀ x ∈ L, 0 ≤ x.2) (h0 : L ≠ []) (h : ∀ x ∈ L, 0 < x.1) (k : ℕ) {m : ℝ} (hm : 0 < m) : 0 < poleSum L k m := by
  refine List.sum_pos _ ?_ (by simpa using h0)
  intro t ht
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ht
  have := hL x hx
  exact div_pos (h x hx) (pow_pos (by linarith) k)

lemma poleSum_neg {L : List (ℝ × ℝ)} (hL : ∀ x ∈ L, 0 ≤ x.2) (h0 : L ≠ []) (h : ∀ x ∈ L, x.1 < 0) (k : ℕ) {m : ℝ} (hm : 0 < m) : poleSum L k m < 0 := by
  have h1 := poleSum_pos (L := L.map fun x => (-x.1, x.2)) (by
    intro x hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
    exact hL y hy) (by simpa using h0) (by
    intro x hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
    simpa using h y hy) k hm
  have e : poleSum (L.map fun x => (-x.1, x.2)) k m = -poleSum L k m := by
    clear * -
    induction L with
    | nil => simp [poleSum]
    | cons x L ih =>
      simp only [poleSum, List.map_cons, List.sum_cons] at ih ⊢
      rw [ih]; ring
  linarith

/-- **Lemma 1** of logistic_peaks.rst. Let `0 ≤ e_1 < … < e_K`, let `g_1, …, g_K` not be 0 (and at least one of them there), and `k ≥ 1`. Then the zeros on `m > 0` of the sum of `g_i / (m + e_i) ^ k`, each counted as often as it is one, are no more than the changes of sign
in `g_1, …, g_K`: so it is for the zeros in every finite set of points. -/
theorem logisticPeaks_zeros {L : List (ℝ × ℝ)} (h0 : L ≠ []) (hr : Rising L) (hz : NoZero L) {k : ℕ} (hk : 1 ≤ k) (T : Finset ℝ) (hT : ∀ t ∈ T, 0 < t) :
    ∑ t ∈ T, analyticOrderAt (poleSum L k) t ≤ (tops L).signVariations := by
  generalize hS : (tops L).signVariations = S
  induction S generalizing L k T with
  | zero =>
    obtain ⟨x, L, rfl⟩ := List.exists_cons_of_ne_nil h0
    refine le_of_eq ?_
    rw [Nat.cast_zero]
    refine Finset.sum_eq_zero fun t ht => ?_
    refine (analyticAt_poleSum hr.2 k (hT t ht)).analyticOrderAt_eq_zero.mpr ?_
    rcases lt_or_gt_of_ne (hz x (by simp)) with a | a
    · exact (poleSum_neg hr.2 h0 (tops_neg hz a hS) k (hT t ht)).ne
    · exact (poleSum_pos hr.2 h0 (tops_pos hz a hS) k (hT t ht)).ne'
  | succ S ih =>
    obtain ⟨x, L, rfl⟩ := List.exists_cons_of_ne_nil h0
    obtain ⟨k, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
    obtain ⟨c, hc, h1, h2⟩ := exists_turn hr.1 hz hS
    have hc0 : 0 < c := (hr.2 x (by simp)).trans_lt hc
    set f := fun m => (m + c) ^ (k + 1) * poleSum (x :: L) (k + 1) m with hf
    have unit : ∀ (n : ℕ) (m : ℝ), 0 < m → AnalyticAt ℝ (fun m : ℝ => (m + c) ^ n) m ∧ analyticOrderAt (fun m : ℝ => (m + c) ^ n) m = 0 := by
      intro n m hm
      have a : AnalyticAt ℝ (fun m : ℝ => (m + c) ^ n) m := (analyticAt_id.add analyticAt_const).pow n
      exact ⟨a, a.analyticOrderAt_eq_zero.mpr (by positivity)⟩
    have o1 : ∀ m, 0 < m → analyticOrderAt f m = analyticOrderAt (poleSum (x :: L) (k + 1)) m := by
      intro m hm
      have := analyticOrderAt_mul (unit (k + 1) m hm).1 (analyticAt_poleSum hr.2 (k + 1) hm)
      rw [(unit (k + 1) m hm).2, zero_add] at this
      exact this
    have o2 : ∀ m, 0 < m → analyticOrderAt (deriv f) m = analyticOrderAt (poleSum (turned c (x :: L)) (k + 2)) m := by
      intro m hm
      have e : deriv f =ᶠ[𝓝 m] (fun m => ((k : ℝ) + 1) * (m + c) ^ k) * poleSum (turned c (x :: L)) (k + 2) := by
        filter_upwards [lt_mem_nhds hm] with t ht
        exact (hasDeriv_turned hr.2 c k ht).deriv
      have a : AnalyticAt ℝ (fun m => ((k : ℝ) + 1) * (m + c) ^ k) m := analyticAt_const.mul (unit k m hm).1
      rw [analyticOrderAt_congr e, analyticOrderAt_mul a (analyticAt_poleSum (by
        intro y hy
        obtain ⟨z, hz', rfl⟩ := List.mem_map.mp hy
        exact hr.2 z hz') _ hm), a.analyticOrderAt_eq_zero.mpr (by positivity), zero_add]
    have hr' : Rising (turned c (x :: L)) := by
      refine ⟨List.pairwise_map.mpr hr.1, ?_⟩
      intro y hy
      obtain ⟨z, hz', rfl⟩ := List.mem_map.mp hy
      exact hr.2 z hz'
    have := order_le_of_deriv (f := f) (S := S) (fun m hm => (unit (k + 1) m hm).1.mul (analyticAt_poleSum hr.2 (k + 1) hm)) (fun T hT => by
      rw [Finset.sum_congr rfl fun t ht => o2 t (hT t ht)]
      exact ih (by simp [turned]) hr' h1 (by omega) T hT h2) T hT
    rw [Finset.sum_congr rfl fun t ht => o1 t (hT t ht)] at this
    exact_mod_cast this

end Surpyval.LogisticPeaksZeros

#print axioms Surpyval.LogisticPeaksZeros.logisticPeaks_zeros
