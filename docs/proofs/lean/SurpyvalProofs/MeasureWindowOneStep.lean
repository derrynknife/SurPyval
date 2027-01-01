import SurpyvalProofs.MeasureWindowGumbel
import SurpyvalProofs.MeasureWindowOne
import SurpyvalProofs.MeasureWindowTilts

/-!
# Units seen through windows: where one step passes through every point

Theorem 36c, part 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`), for the Weibull, the Gumbel and the GumbelLEV. At the age `x j` of
some point a step has the plotted chance `p j`, and with 0 before that age and 1 after it it has the plotted chance of every point: `p i = step (x j) (p j) (x i)`. There are
points at two ages or more.

* `above_the_step`, `gumbel_above_the_step`, `lev_above_the_step`: every member has a sum of squares above 0, which is that of the step.
* `near_the_step`, `gumbel_near_the_step`, `lev_near_the_step`: and there are members that have one as near to 0 as one likes.
* `none_by_one_step`, `gumbel_none_by_one_step`, `lev_none_by_one_step`: so there is no best answer.

The package takes the points of one age in one window together before it looks at anything: one point with their number, or their weights added, and the mean of their plotted
chances.

* `joined_off`: that changes the sum of squares by one number, which is the same for all laws. `joined_points`: what is left is as the points were.
* `joined_least`, `joined_gumbel`, `joined_lev`, `joined_line`: so the best answers are the same, and there is none for the one if there is none for the other.
-/

open Real Set

namespace Surpyval.MeasureWindowOneStep

open MeasureWindowSquares MeasureWindowGumbel

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ}

/-! ## One step through every point -/

section Weibulls

variable {a : ι → ℝ} {b : ι → WithTop ℝ}

/-- Members come as near to the sum of squares of a limit law as one likes. -/
lemma near_a_limit {L : ι → ℝ} (hs : Points w p a x b) (hL : IsLimitLaw a x b L) {ε : ℝ} (hε : 0 < ε) : ∃ α β, 0 < α ∧ 0 < β ∧ squares w p a x b α β < off w p L + ε := by
  have k : L ∈ closure (members a x b) := by rw [closure_members hs]; exact Or.inr hL
  have o : IsOpen {F : ι → ℝ | off w p F < off w p L + ε} := isOpen_lt off_continuous continuous_const
  obtain ⟨F, hF, α, β, h1, h2, rfl⟩ := mem_closure_iff.mp k _ o (by simpa using hε)
  exact ⟨α, β, h1, h2, hF⟩

/-- The step has a sum of squares of 0. -/
lemma step_through {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) : off w p (fun i => step (x j) (p j) (x i)) = 0 := by
  rw [off]; exact Finset.sum_eq_zero fun i _ => by rw [← fits i]; ring

/-- **Every member has a sum of squares above that of the step**, which is 0: at a point of another age the plotted chance is 0 or 1, and that of a member between them. -/
theorem above_the_step (hs : Points w p a x b) {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) (two : ∃ i, x i ≠ x j) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) :
    0 < squares w p a x b α β := by
  obtain ⟨i, hi⟩ := two
  refine Finset.sum_pos' (fun i _ => mul_nonneg (hs.weight i).le (sq_nonneg _)) ⟨i, Finset.mem_univ i, mul_pos (hs.weight i) (sq_pos_of_ne_zero ?_)⟩
  have m := given_mem hα hβ (hs.start i) (hs.after i) (hs.before i)
  rw [fits i, step]
  rcases lt_or_gt_of_ne hi with h | h
  · rw [ite_eq_left h, sub_zero]; exact m.1.ne'
  · rw [ite_eq_right h.not_gt, ite_eq_right hi]; exact (sub_neg.mpr m.2).ne

/-- **And members come as near to it as one likes.** -/
theorem near_the_step (hs : Points w p a x b) {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) {ε : ℝ} (hε : 0 < ε) :
    ∃ α β, 0 < α ∧ 0 < β ∧ squares w p a x b α β < ε := by
  have k := near_a_limit hs (.step ((hs.start j).trans_lt (hs.after j)) (hs.chance j)) hε
  rwa [step_through fits, zero_add] at k

/-- **Theorem 36c, part 3, for the Weibull**: one step passes through every point, and there are points at two ages or more. Then there is no best answer. -/
theorem none_by_one_step (hs : Points w p a x b) {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) (two : ∃ i, x i ≠ x j) : ¬∃ α β, IsLeast w p a x b α β := by
  rintro ⟨α, β, h1, h2, h⟩
  obtain ⟨α', β', h1', h2', k⟩ := near_the_step hs fits (above_the_step hs fits two h1 h2)
  exact absurd (h α' β' h1' h2') (not_le.mpr k)

end Weibulls

section Gumbels

variable {m : ι → WithBot ℝ} {b : ι → WithTop ℝ}

/-- On the exponentials of the ages it is the same step. -/
lemma fits_exp {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) : ∀ i, p i = step (exp (x j)) (p j) (exp (x i)) := fun i => by rw [step_is]; exact fits i

theorem gumbel_above_the_step (hs : Ages w p m x b) {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) (two : ∃ i, x i ≠ x j) {μ σ : ℝ} (hσ : 0 < σ) :
    0 < gumbelSquares w p m x b μ σ := by
  rw [gumbel_squares hσ]
  exact above_the_step (weibull_points hs) (fits_exp fits) (two.imp fun i h => exp_injective.ne h) (exp_pos μ) (one_div_pos.mpr hσ)

theorem gumbel_near_the_step (hs : Ages w p m x b) {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) {ε : ℝ} (hε : 0 < ε) :
    ∃ μ σ, 0 < σ ∧ gumbelSquares w p m x b μ σ < ε := by
  obtain ⟨α, β, h1, h2, k⟩ := near_the_step (weibull_points hs) (fits_exp fits) hε
  exact ⟨log α, 1 / β, one_div_pos.mpr h2, by rwa [← weibull_squares h1 h2]⟩

/-- **Theorem 36c, part 3, for the Gumbel.** -/
theorem gumbel_none_by_one_step (hs : Ages w p m x b) {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) (two : ∃ i, x i ≠ x j) :
    ¬∃ μ σ, Best (gumbelSquares w p m x b) μ σ := by
  rintro ⟨μ, σ, hσ, h⟩
  obtain ⟨μ', σ', hσ', k⟩ := gumbel_near_the_step hs fits (gumbel_above_the_step hs fits two hσ)
  exact absurd (h μ' σ' hσ') (not_le.mpr k)

/-- With the ages turned round a step is a step: 0 before the age `-x j`, `1 - p j` at it, and 1 after it. -/
lemma fits_turned {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) : ∀ i, 1 - p i = step (-x j) (1 - p j) (-x i) := fun i => by
  have k := step_turned (t := x j) (q := 1 - p j) (x := x i)
  rw [sub_sub_cancel, ← fits i] at k
  linarith

theorem lev_above_the_step (hs : Ages w p m x b) {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) (two : ∃ i, x i ≠ x j) {μ σ : ℝ} (hσ : 0 < σ) :
    0 < levSquares w p m x b μ σ := by
  rw [lev_squares hs hσ]
  exact gumbel_above_the_step (turned_points hs) (j := j) (fits_turned fits) (two.imp fun i h => neg_injective.ne h) hσ

theorem lev_near_the_step (hs : Ages w p m x b) {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) {ε : ℝ} (hε : 0 < ε) : ∃ μ σ, 0 < σ ∧ levSquares w p m x b μ σ < ε := by
  obtain ⟨μ, σ, hσ, k⟩ := gumbel_near_the_step (turned_points hs) (j := j) (fits_turned fits) hε
  exact ⟨-μ, σ, hσ, by rwa [lev_squares hs hσ, neg_neg]⟩

/-- **Theorem 36c, part 3, for the GumbelLEV.** -/
theorem lev_none_by_one_step (hs : Ages w p m x b) {j : ι} (fits : ∀ i, p i = step (x j) (p j) (x i)) (two : ∃ i, x i ≠ x j) :
    ¬∃ μ σ, Best (levSquares w p m x b) μ σ := by
  rintro ⟨μ, σ, hσ, h⟩
  obtain ⟨μ', σ', hσ', k⟩ := lev_near_the_step hs fits (lev_above_the_step hs fits two hσ)
  exact absurd (h μ' σ' hσ') (not_le.mpr k)

end Gumbels

/-! ## The points of one age in one window taken together -/

section Joined

variable {γ : Type*} [Fintype γ] {g : ι → γ}

open Classical in
/-- The weights of the points that `g` takes to `k`, added. -/
noncomputable def joinedWeight (w : ι → ℝ) (g : ι → γ) (k : γ) : ℝ := ∑ i with g i = k, w i

open Classical in
/-- The mean of their plotted chances, by the weights. -/
noncomputable def joinedMean (w p : ι → ℝ) (g : ι → γ) (k : γ) : ℝ := (∑ i with g i = k, w i * p i) / joinedWeight w g k

lemma joinedWeight_pos (hw : ∀ i, 0 < w i) (hg : Function.Surjective g) (k : γ) : 0 < joinedWeight w g k := by
  classical
  obtain ⟨i, hi⟩ := hg k
  rw [joinedWeight]
  convert Finset.sum_pos (s := Finset.univ.filter fun i => g i = k) (f := w) (fun i _ => hw i) ⟨i, by simp [hi]⟩

/-- **The sum of squares of a law at the points is that at the points taken together**, with their weights added and the means of their plotted chances, and one number more, which
has nothing of the law in it. (`g` says which of them the point `i` goes into, and `F` is the law's chance at each of these.) -/
theorem joined_off (hw : ∀ i, 0 < w i) (hg : Function.Surjective g) (F : γ → ℝ) :
    off w p (fun i => F (g i)) = off (joinedWeight w g) (joinedMean w p g) F + ∑ i, w i * (p i - joinedMean w p g (g i)) ^ 2 := by
  classical
  have fib : ∀ f : ι → ℝ, ∑ i, f i = ∑ k, ∑ i with g i = k, f i := fun f => (Finset.sum_fiberwise Finset.univ g f).symm
  rw [off, off, fib, fib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  have W0 := joinedWeight_pos hw hg k
  have W : ∑ i with g i = k, w i = joinedWeight w g k := by rw [joinedWeight]
  have M : ∑ i with g i = k, w i * p i = joinedMean w p g k * joinedWeight w g k := by rw [joinedMean, div_mul_cancel₀ _ W0.ne']
  set m := joinedMean w p g k
  have e : ∀ i ∈ Finset.univ.filter (fun i => g i = k), w i * (F (g i) - p i) ^ 2 =
      w i * (p i - joinedMean w p g (g i)) ^ 2 + ((F k ^ 2 - m ^ 2) * w i - 2 * (F k - m) * (w i * p i)) := fun i hi => by
    rw [(Finset.mem_filter.mp hi).2]; ring
  rw [Finset.sum_congr rfl e, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, W, M]
  ring

lemma joinedMean_mem (hw : ∀ i, 0 < w i) (hg : Function.Surjective g) (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) (k : γ) : joinedMean w p g k ∈ Icc (0 : ℝ) 1 := by
  classical
  have W0 := joinedWeight_pos hw hg k
  refine ⟨div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (hw i).le (hp i).1) W0.le, (div_le_one W0).mpr ?_⟩
  rw [joinedWeight]
  exact Finset.sum_le_sum fun i _ => mul_le_of_le_one_right (hw i).le (hp i).2

section Weibulls

variable {a y : γ → ℝ} {b : γ → WithTop ℝ}

/-- The points taken together are points as the theorems ask. -/
theorem joined_points (hs : Points w p (fun i => a (g i)) (fun i => y (g i)) fun i => b (g i)) (hg : Function.Surjective g) :
    Points (joinedWeight w g) (joinedMean w p g) a y b where
  weight := joinedWeight_pos hs.weight hg
  chance := joinedMean_mem hs.weight hg hs.chance
  start := fun k => by obtain ⟨i, rfl⟩ := hg k; exact hs.start i
  after := fun k => by obtain ⟨i, rfl⟩ := hg k; exact hs.after i
  before := fun k => by obtain ⟨i, rfl⟩ := hg k; exact hs.before i

lemma joined_squares (hw : ∀ i, 0 < w i) (hg : Function.Surjective g) (α β : ℝ) :
    squares w p (fun i => a (g i)) (fun i => y (g i)) (fun i => b (g i)) α β =
      squares (joinedWeight w g) (joinedMean w p g) a y b α β + ∑ i, w i * (p i - joinedMean w p g (g i)) ^ 2 :=
  joined_off hw hg fun k => given α β (a k) (y k) (b k)

/-- **The best Weibulls are the same.** -/
theorem joined_least (hw : ∀ i, 0 < w i) (hg : Function.Surjective g) {α β : ℝ} :
    IsLeast w p (fun i => a (g i)) (fun i => y (g i)) (fun i => b (g i)) α β ↔ IsLeast (joinedWeight w g) (joinedMean w p g) a y b α β := by
  simp only [MeasureWindowSquares.IsLeast, joined_squares hw hg, add_le_add_iff_right]

/-- **So they are with the shape held.** -/
theorem joined_line (hw : ∀ i, 0 < w i) (hg : Function.Surjective g) {α β : ℝ} :
    MeasureWindowOne.IsBest w p (fun i => a (g i)) (fun i => y (g i)) (fun i => b (g i)) β α ↔ MeasureWindowOne.IsBest (joinedWeight w g) (joinedMean w p g) a y b β α := by
  simp only [MeasureWindowOne.IsBest, joined_squares hw hg, add_le_add_iff_right]

end Weibulls

variable {y : γ → ℝ} {m : γ → WithBot ℝ} {b : γ → WithTop ℝ} {μ σ : ℝ}

theorem joined_ages (hs : Ages w p (fun i => m (g i)) (fun i => y (g i)) fun i => b (g i)) (hg : Function.Surjective g) :
    Ages (joinedWeight w g) (joinedMean w p g) m y b where
  weight := joinedWeight_pos hs.weight hg
  chance := joinedMean_mem hs.weight hg hs.chance
  after := fun k => by obtain ⟨i, rfl⟩ := hg k; exact hs.after i
  before := fun k => by obtain ⟨i, rfl⟩ := hg k; exact hs.before i

/-- **The best Gumbels are the same.** -/
theorem joined_gumbel (hw : ∀ i, 0 < w i) (hg : Function.Surjective g) :
    Best (gumbelSquares w p (fun i => m (g i)) (fun i => y (g i)) fun i => b (g i)) μ σ ↔ Best (gumbelSquares (joinedWeight w g) (joinedMean w p g) m y b) μ σ := by
  have e : ∀ μ σ, gumbelSquares w p (fun i => m (g i)) (fun i => y (g i)) (fun i => b (g i)) μ σ =
      gumbelSquares (joinedWeight w g) (joinedMean w p g) m y b μ σ + ∑ i, w i * (p i - joinedMean w p g (g i)) ^ 2 := fun μ σ =>
    joined_off hw hg fun k => chanceIn (gumbel μ σ) (m k) (y k) (b k)
  simp only [Best, e, add_le_add_iff_right]

/-- **And the best GumbelLEVs.** -/
theorem joined_lev (hw : ∀ i, 0 < w i) (hg : Function.Surjective g) :
    Best (levSquares w p (fun i => m (g i)) (fun i => y (g i)) fun i => b (g i)) μ σ ↔ Best (levSquares (joinedWeight w g) (joinedMean w p g) m y b) μ σ := by
  have e : ∀ μ σ, levSquares w p (fun i => m (g i)) (fun i => y (g i)) (fun i => b (g i)) μ σ =
      levSquares (joinedWeight w g) (joinedMean w p g) m y b μ σ + ∑ i, w i * (p i - joinedMean w p g (g i)) ^ 2 := fun μ σ =>
    joined_off hw hg fun k => chanceIn (gumbelLEV μ σ) (m k) (y k) (b k)
  simp only [Best, e, add_le_add_iff_right]

end Joined

end Surpyval.MeasureWindowOneStep

#print axioms Surpyval.MeasureWindowOneStep.above_the_step
#print axioms Surpyval.MeasureWindowOneStep.near_the_step
#print axioms Surpyval.MeasureWindowOneStep.none_by_one_step
#print axioms Surpyval.MeasureWindowOneStep.gumbel_none_by_one_step
#print axioms Surpyval.MeasureWindowOneStep.lev_none_by_one_step
#print axioms Surpyval.MeasureWindowOneStep.joined_off
#print axioms Surpyval.MeasureWindowOneStep.joined_points
#print axioms Surpyval.MeasureWindowOneStep.joined_least
#print axioms Surpyval.MeasureWindowOneStep.joined_line
#print axioms Surpyval.MeasureWindowOneStep.joined_gumbel
#print axioms Surpyval.MeasureWindowOneStep.joined_lev
