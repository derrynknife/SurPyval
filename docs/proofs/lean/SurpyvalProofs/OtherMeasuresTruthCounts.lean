import Mathlib

/-!
# The plotted chances go to the truth: the counts

`docs/proofs/other_measures.rst`, "The middle" in the proof of Theorem 29, which Theorem 33 uses too. There is no chance in this file. A unit `k` fails at the age `t k` if it is not taken off
before, at `c k`. That is a number of `EReal`: `⊤` for a unit that is not taken off, `⊥` for one taken off at the age 0, on the scale of the log. If the numbers of failures and of units on test,
over `n`, go to `A` and `B` at the ages of a grid, the Nelson-Aalen sum goes to the cumulative hazard, and the chances of failure go to the true ones uniformly.

The page takes both counts to converge uniformly, by the theorem of Glivenko and Cantelli. Here it is enough that they do at the ages of a grid: the errors of the cells add up to at most the largest
rise of `A` over a cell, over `B` at the end.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresTruthCounts

/-! ## The data -/

section Data
variable (t : ℕ → ℝ) (c : ℕ → EReal)

/-- The unit `k` is seen to fail. -/
def Fails (k : ℕ) : Prop := (t k : EReal) ≤ c k

open Classical in
/-- The number of the first `n` units seen to fail up to the age `z`. -/
noncomputable def failed (n : ℕ) (z : ℝ) : ℕ := ((Finset.range n).filter fun k => Fails t c k ∧ t k ≤ z).card
open Classical in
/-- The number on test just before the age `z`. -/
noncomputable def onTest (n : ℕ) (z : ℝ) : ℕ := ((Finset.range n).filter fun k => z ≤ t k ∧ (z : EReal) ≤ c k).card
open Classical in
/-- The Nelson-Aalen sum up to the age `z`: each failure adds 1 over the number on test at its age. -/
noncomputable def hazard (n : ℕ) (z : ℝ) : ℝ := ∑ k ∈ (Finset.range n).filter fun k => Fails t c k ∧ t k ≤ z, 1 / (onTest t c n (t k) : ℝ)
/-- The Nelson-Aalen chance of failure by the age `z`. -/
noncomputable def chance (n : ℕ) (z : ℝ) : ℝ := 1 - exp (-hazard t c n z)

variable {t c}

lemma onTest_anti (n : ℕ) : Antitone (onTest t c n) := fun x y h => by
  classical
  refine Finset.card_le_card fun k hk => ?_
  simp only [Finset.mem_filter] at hk ⊢
  exact ⟨hk.1, h.trans hk.2.1, (EReal.coe_le_coe_iff.2 h).trans hk.2.2⟩

/-- A unit that fails is on test then. -/
lemma onTest_pos {n k : ℕ} (hk : k < n) (h : Fails t c k) : 0 < onTest t c n (t k) := by
  classical
  exact Finset.card_pos.2 ⟨k, Finset.mem_filter.2 ⟨Finset.mem_range.2 hk, le_rfl, h⟩⟩

lemma hazard_mono (n : ℕ) : Monotone (hazard t c n) := fun x y h => by
  classical
  refine Finset.sum_le_sum_of_subset_of_nonneg (fun k hk => ?_) fun _ _ _ => by positivity
  simp only [Finset.mem_filter] at hk ⊢
  exact ⟨hk.1, hk.2.1, hk.2.2.trans h⟩

lemma hazard_nonneg (n : ℕ) (z : ℝ) : 0 ≤ hazard t c n z := Finset.sum_nonneg fun _ _ => by positivity

lemma chance_mono (n : ℕ) : Monotone (chance t c n) := fun x y h => by
  have := exp_le_exp.2 (neg_le_neg (hazard_mono (t := t) (c := c) n h)); unfold chance; linarith
lemma chance_nonneg (n : ℕ) (z : ℝ) : 0 ≤ chance t c n z := by
  have := exp_le_one_iff.2 (neg_nonpos.2 (hazard_nonneg (t := t) (c := c) n z)); unfold chance; linarith
lemma chance_lt_one (n : ℕ) (z : ℝ) : chance t c n z < 1 := by unfold chance; linarith [exp_pos (-hazard t c n z)]

/-- Over a cell from `x` to `y` the sum grows by the number of failures in it over some number between those on test at its ends. -/
lemma hazard_cell {n : ℕ} {x y : ℝ} (h : x ≤ y) (hy : 0 < onTest t c n y) :
    ((failed t c n y : ℝ) - failed t c n x) / onTest t c n x ≤ hazard t c n y - hazard t c n x ∧ hazard t c n y - hazard t c n x ≤ ((failed t c n y : ℝ) - failed t c n x) / onTest t c n y := by
  classical
  set A := (Finset.range n).filter fun k => Fails t c k ∧ t k ≤ x with hA
  set B := (Finset.range n).filter fun k => Fails t c k ∧ t k ≤ y with hB
  have sub : A ⊆ B := fun k hk => by
    simp only [hA, hB, Finset.mem_filter] at hk ⊢; exact ⟨hk.1, hk.2.1, hk.2.2.trans h⟩
  have e1 : hazard t c n y - hazard t c n x = ∑ k ∈ B \ A, 1 / (onTest t c n (t k) : ℝ) := by
    rw [Finset.sum_sdiff_eq_sub sub]; rfl
  have e2 : (failed t c n y : ℝ) - failed t c n x = ((B \ A).card : ℝ) := by
    rw [Finset.card_sdiff_of_subset sub, Nat.cast_sub (Finset.card_le_card sub)]; rfl
  have cell : ∀ k ∈ B \ A, x ≤ t k ∧ t k ≤ y := fun k hk => by
    simp only [hA, hB, Finset.mem_sdiff, Finset.mem_filter, not_and, not_le] at hk
    exact ⟨(hk.2 hk.1.1 hk.1.2.1).le, hk.1.2.2⟩
  have hy' : (0:ℝ) < onTest t c n y := by exact_mod_cast hy
  rw [e1, e2, div_eq_mul_one_div, div_eq_mul_one_div (_ : ℝ) (onTest t c n y : ℝ), ← nsmul_eq_mul, ← nsmul_eq_mul, ← Finset.sum_const, ← Finset.sum_const]
  constructor
  · refine Finset.sum_le_sum fun k hk => one_div_le_one_div_of_le (hy'.trans_le ?_) ?_
    · exact_mod_cast onTest_anti n (cell k hk).2
    · exact_mod_cast onTest_anti n (cell k hk).1
  · refine Finset.sum_le_sum fun k hk => one_div_le_one_div_of_le hy' ?_
    exact_mod_cast onTest_anti n (cell k hk).2

/-- Up to `x` the sum is at most the number of failures over that on test at `x`. -/
lemma hazard_first {n : ℕ} {x : ℝ} (hx : 0 < onTest t c n x) : hazard t c n x ≤ (failed t c n x : ℝ) / onTest t c n x := by
  classical
  have hx' : (0:ℝ) < onTest t c n x := by exact_mod_cast hx
  rw [div_eq_mul_one_div, failed, ← nsmul_eq_mul, ← Finset.sum_const]
  refine Finset.sum_le_sum fun k hk => one_div_le_one_div_of_le hx' ?_
  exact_mod_cast onTest_anti n (Finset.mem_filter.1 hk).2.2

end Data

/-! ## A grid -/

/-- The ages below `z` by a rational number. -/
def Grid (z : ℝ) : Set ℝ := range fun q : ℚ => z - q

lemma grid_countable (z : ℝ) : (Grid z).Countable := countable_range _
lemma self_mem_grid (z : ℝ) : z ∈ Grid z := ⟨0, by simp⟩
lemma grid_sub {x z : ℝ} (h : x ∈ Grid z) : Grid x ⊆ Grid z := by
  rintro _ ⟨q, rfl⟩; obtain ⟨q', rfl⟩ := h
  exact ⟨q' + q, by push_cast; ring⟩

/-- What rises without a jump from 0 is cut by a grid into cells with a rise of `ε` at most. -/
lemma exists_grid {A : ℝ → ℝ} (cont : Continuous A) (low : Tendsto A atBot (𝓝 0)) (z : ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∃ (m : ℕ) (x : ℕ → ℝ), x m = z ∧ (∀ i, x i ∈ Grid z) ∧ Monotone x ∧ A (x 0) ≤ ε ∧ ∀ i < m, A (x (i + 1)) - A (x i) ≤ ε := by
  obtain ⟨N, hN⟩ : ∃ N : ℕ, A (z - N) ≤ ε := by
    have : Tendsto (fun N : ℕ => A (z - N)) atTop (𝓝 0) := low.comp (tendsto_atBot_add_const_left _ z (tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop))
    exact (this.eventually (ge_mem_nhds hε)).exists
  obtain ⟨δ, hδ, un⟩ := Metric.uniformContinuousOn_iff.1 (isCompact_Icc.uniformContinuousOn_of_continuous (s := Icc (z - N) z) cont.continuousOn) ε hε
  obtain ⟨m, hm⟩ := exists_nat_gt (N / δ)
  have m0 : (0:ℝ) < m + 1 := by positivity
  have st : N / ((m:ℝ) + 1) < δ := by
    rw [div_lt_iff₀ m0]; rw [div_lt_iff₀ hδ] at hm; nlinarith
  have mono : Monotone fun i : ℕ => z - (N - i * (N / ((m:ℝ) + 1))) := monotone_nat_of_le_succ fun i => by
    have : 0 ≤ N / ((m:ℝ) + 1) := by positivity
    push_cast; linarith
  have last : z - (N - ((m + 1 : ℕ):ℝ) * (N / ((m:ℝ) + 1))) = z := by push_cast; field_simp; ring
  refine ⟨m + 1, fun i => z - (N - i * (N / ((m:ℝ) + 1))), last, fun i => ⟨N - i * (N / (m + 1)), by push_cast; ring⟩, mono, by simpa using hN, fun i hi => ?_⟩
  have a : ∀ i : ℕ, i ≤ m + 1 → z - (N - i * (N / ((m:ℝ) + 1))) ∈ Icc (z - (N:ℝ)) z := fun i hi => by
    have l := mono (Nat.zero_le i); have r := mono hi
    simp only at l r
    rw [last] at r
    exact ⟨by simpa using l, r⟩
  have d := un _ (a (i + 1) hi) _ (a i hi.le) (by
    rw [Real.dist_eq, show z - (N - ((i + 1 : ℕ):ℝ) * (N / ((m:ℝ) + 1))) - (z - (N - i * (N / ((m:ℝ) + 1)))) = N / ((m:ℝ) + 1) by push_cast; ring, abs_of_nonneg (by positivity)]
    exact st)
  rw [Real.dist_eq] at d
  exact ((le_abs_self _).trans_lt d).le

/-- Chances that rise, and go to a limit without jumps at the ages of a grid, go to it uniformly up to its last age. -/
lemma uniform_of_grid {f : ℕ → ℝ → ℝ} {G : ℝ → ℝ} {a : ℝ} (up : ∀ n, Monotone (f n)) (pos : ∀ n x, 0 ≤ f n x) (cont : Continuous G) (mono : Monotone G) (low : Tendsto G atBot (𝓝 0))
    (h : ∀ x ∈ Grid a, x ≤ a → Tendsto (fun n => f n x) atTop (𝓝 (G x))) {ε : ℝ} (hε : 0 < ε) : ∀ᶠ n in atTop, ∀ x ≤ a, |f n x - G x| ≤ ε := by
  obtain ⟨m, x, xm, xg, xmono, x0, cell⟩ := exists_grid cont low a (half_pos hε)
  have G0 : ∀ x, 0 ≤ G x := fun x => mono.le_of_tendsto low x
  have ev : ∀ᶠ n in atTop, ∀ i ∈ Finset.range (m + 1), |f n (x i) - G (x i)| < ε / 2 :=
    (Finset.range (m + 1)).eventually_all.2 fun i hi => by
      simpa only [Real.dist_eq] using Metric.tendsto_nhds.1 (h _ (xg i) (xm ▸ xmono (Nat.lt_succ_iff.1 (Finset.mem_range.1 hi)))) _ (half_pos hε)
  filter_upwards [ev] with n hn y hy
  -- by the first point of the grid that is not below `y`
  have ex : ∃ i, y ≤ x i := ⟨m, by rw [xm]; exact hy⟩
  classical
  have hi := Nat.find_spec ex
  have hm : Nat.find ex ≤ m := Nat.find_min' ex (by rw [xm]; exact hy)
  have least := fun j => Nat.find_min (m := j) ex
  generalize Nat.find ex = i at hi hm least
  have k := abs_lt.1 (hn i (Finset.mem_range.2 (by omega)))
  have u1 := up n hi
  have u2 := mono hi
  rcases Nat.eq_zero_or_pos i with rfl | ip
  · rw [abs_le]; constructor <;> linarith [pos n y, G0 y]
  · obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by omega⟩
    have l := not_le.1 (least j (by omega))
    have k' := abs_lt.1 (hn j (Finset.mem_range.2 (by omega)))
    have v1 := up n l.le
    have v2 := mono l.le
    have := cell j (by omega)
    rw [abs_le]; constructor <;> linarith

/-! ## The sum goes to the cumulative hazard -/

/-- What is known of the limits `A` of the share seen to fail, and `B` of the share on test, and the cumulative hazard `L`: over a stretch `L` grows by the growth of `A` over some number between
the values of `B` at its ends. -/
structure Limits (A B L : ℝ → ℝ) (a : ℝ) : Prop where
  cont : Continuous A
  mono : Monotone A
  low : Tendsto A atBot (𝓝 0)
  anti : Antitone B
  pos : 0 < B a
  first : ∀ x ≤ a, 0 ≤ L x ∧ L x * B x ≤ A x
  cell : ∀ x y, x ≤ y → y ≤ a → A y - A x ≤ (L y - L x) * B x ∧ (L y - L x) * B y ≤ A y - A x

lemma Limits.of_le {A B L : ℝ → ℝ} {a x : ℝ} (h : Limits A B L a) (hx : x ≤ a) : Limits A B L x :=
  ⟨h.cont, h.mono, h.low, h.anti, h.pos.trans_le (h.anti hx), fun y hy => h.first y (hy.trans hx), fun y z hyz hz => h.cell y z hyz (hz.trans hx)⟩

variable {t : ℕ → ℝ} {c : ℕ → EReal}

/-- The two counts go to their limits at the ages of the grid of `a`. -/
def Counts (t : ℕ → ℝ) (c : ℕ → EReal) (A B : ℝ → ℝ) (a : ℝ) : Prop :=
  ∀ x ∈ Grid a, Tendsto (fun n : ℕ => (failed t c n x : ℝ) / n) atTop (𝓝 (A x)) ∧ Tendsto (fun n : ℕ => (onTest t c n x : ℝ) / n) atTop (𝓝 (B x))

lemma over_n {n : ℕ} (hn : 0 < n) (x y : ℝ) : x / y = x / n / (y / n) := by
  have : (0:ℝ) < n := by exact_mod_cast hn
  rcases eq_or_ne y 0 with rfl | h
  · simp
  · field_simp

/-- **The middle** of the proof of Theorem 29 of other_measures.rst: the Nelson-Aalen sum goes to the cumulative hazard. -/
theorem hazard_to {A B L : ℝ → ℝ} {a : ℝ} (hl : Limits A B L a) (hc : Counts t c A B a) : Tendsto (fun n => hazard t c n a) atTop (𝓝 (L a)) := by
  have key : ∀ ε > 0, ∀ δ > 0, ∀ᶠ n in atTop, |hazard t c n a - L a| ≤ ε / B a + δ := by
    intro ε hε
    obtain ⟨m, x, xm, xg, xmono, x0, cell⟩ := exists_grid hl.cont hl.low a hε
    have le : ∀ i ≤ m, x i ≤ a := fun i hi => xm ▸ xmono hi
    have Bp : ∀ i ≤ m, 0 < B (x i) := fun i hi => hl.pos.trans_le (hl.anti (le i hi))
    have Yp : ∀ i ≤ m, ∀ᶠ n in atTop, 0 < onTest t c n (x i) ∧ 0 < n := fun i hi => by
      filter_upwards [(hc _ (xg i)).2.eventually_const_lt (Bp i hi), eventually_gt_atTop 0] with n h h0
      refine ⟨Nat.pos_of_ne_zero fun e => ?_, h0⟩
      rw [e] at h; simp at h
    have all : ∀ i ≤ m, ∀ δ > 0, ∀ᶠ n in atTop, |hazard t c n (x i) - L (x i)| ≤ ε / B (x i) + δ := by
      intro i
      induction i with
      | zero =>
        intro hi δ hδ
        have lim := (hc _ (xg 0)).1.div (hc _ (xg 0)).2 (Bp 0 hi).ne'
        have b1 : A (x 0) / B (x 0) ≤ ε / B (x 0) := div_le_div_of_nonneg_right x0 (Bp 0 hi).le
        have b2 : L (x 0) ≤ ε / B (x 0) := ((le_div_iff₀ (Bp 0 hi)).2 (hl.first _ (le 0 hi)).2).trans b1
        filter_upwards [Yp 0 hi, lim.eventually_lt_const (show A (x 0) / B (x 0) < ε / B (x 0) + δ by linarith)] with n h1 h2
        simp only [Pi.div_apply] at h2
        rw [← over_n h1.2] at h2
        have f := hazard_first h1.1
        have := hazard_nonneg (t := t) (c := c) n (x 0)
        have := (hl.first _ (le 0 hi)).1
        rw [abs_le]; constructor <;> linarith
      | succ i ih =>
        intro hi δ hδ
        have hi' : i ≤ m := by omega
        have s := xmono (Nat.le_succ i)
        have num := (hc _ (xg (i + 1))).1.sub (hc _ (xg i)).1
        have lo := num.div (hc _ (xg i)).2 (Bp i hi').ne'
        have up := num.div (hc _ (xg (i + 1))).2 (Bp (i + 1) hi).ne'
        obtain ⟨c1, c2⟩ := hl.cell _ _ s (le _ hi)
        have d1 : (A (x (i + 1)) - A (x i)) / B (x i) ≤ L (x (i + 1)) - L (x i) := (div_le_iff₀ (Bp i hi')).2 c1
        have d2 : L (x (i + 1)) - L (x i) ≤ (A (x (i + 1)) - A (x i)) / B (x (i + 1)) := (le_div_iff₀ (Bp _ hi)).2 c2
        have gap : (A (x (i + 1)) - A (x i)) / B (x (i + 1)) - (A (x (i + 1)) - A (x i)) / B (x i) ≤ ε / B (x (i + 1)) - ε / B (x i) := by
          have q : 1 / B (x i) ≤ 1 / B (x (i + 1)) := one_div_le_one_div_of_le (Bp _ hi) (hl.anti s)
          have r := cell i (by omega)
          have := mul_le_mul_of_nonneg_right r (sub_nonneg.2 q)
          calc _ = (A (x (i + 1)) - A (x i)) * (1 / B (x (i + 1)) - 1 / B (x i)) := by ring
            _ ≤ _ := this
            _ = _ := by ring
        filter_upwards [ih hi' (δ / 2) (half_pos hδ), Yp i hi', Yp _ hi, lo.eventually_const_lt (show (A (x (i + 1)) - A (x i)) / B (x i) - δ / 2 < _ by linarith),
          up.eventually_lt_const (show _ < (A (x (i + 1)) - A (x i)) / B (x (i + 1)) + δ / 2 by linarith)] with n h1 h2 h3 h4 h5
        simp only [Pi.div_apply, ← sub_div] at h4 h5
        rw [← over_n h2.2] at h4 h5
        obtain ⟨g1, g2⟩ := hazard_cell s h3.1
        rw [abs_le] at h1 ⊢
        constructor <;> linarith [h1.1, h1.2]
    intro δ hδ
    have := all m le_rfl δ hδ
    rwa [xm] at this
  refine Metric.tendsto_nhds.2 fun η hη => ?_
  have p := hl.pos
  filter_upwards [key (η / 4 * B a) (by positivity) (η / 4) (by linarith)] with n hn
  rw [mul_div_assoc, div_self p.ne', mul_one] at hn
  rw [Real.dist_eq]; linarith

/-- The same at every age of the grid. -/
lemma hazard_along {A B L : ℝ → ℝ} {a : ℝ} (hl : Limits A B L a) (hc : Counts t c A B a) : ∀ x ∈ Grid a, x ≤ a → Tendsto (fun n => hazard t c n x) atTop (𝓝 (L x)) :=
  fun _ hx le => hazard_to (hl.of_le le) fun y hy => hc y (grid_sub hx hy)

/-- If the cumulative hazard is `- log (1 - G)`, the Nelson-Aalen chances go to `G`, uniformly up to `a`. -/
lemma chance_along {A B G : ℝ → ℝ} {a : ℝ} (hl : Limits A B (fun z => -log (1 - G z)) a) (hc : Counts t c A B a) (cont : Continuous G) (mono : Monotone G) (low : Tendsto G atBot (𝓝 0))
    (lt : G a < 1) : ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ≤ a, |chance t c n x - G x| ≤ ε := fun ε hε => by
  refine uniform_of_grid (f := chance t c) chance_mono chance_nonneg cont mono low (fun x hx le => ?_) hε
  have lt' : 0 < 1 - G x := by linarith [mono le]
  have := ((hazard_along hl hc x hx le).neg.rexp).const_sub 1
  simp only [neg_neg, exp_log lt', sub_sub_cancel] at this
  exact this

end Surpyval.OtherMeasuresTruthCounts

#print axioms Surpyval.OtherMeasuresTruthCounts.uniform_of_grid
#print axioms Surpyval.OtherMeasuresTruthCounts.hazard_to
