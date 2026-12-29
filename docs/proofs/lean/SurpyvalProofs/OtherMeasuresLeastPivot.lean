import SurpyvalProofs.OtherMeasuresLeastRule
import SurpyvalProofs.OtherMeasuresBases

/-!
# The pivot for least squares

`docs/proofs/other_measures.rst`, Theorem 32 for the seven families. `best_answers_move`: the best answers for the ages `u + b z` are `(u + b U, b B)` for the best answers `(U, B)` for the `z`, for any choice of the points, the chances and the
weights by the order of the rows and which of them failed. For the three plans there always is one (`plan_best_exists`), and with the rule that takes the least spread, and of several with it the least place, the intervals are exact (`least_exact`).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory
open Surpyval.DirectSpacingsLaw Surpyval.OtherMeasuresSquares Surpyval.OtherMeasuresSquaresFamilies Surpyval.OtherMeasuresTruth Surpyval.OtherMeasuresPivotLaw Surpyval.OtherMeasuresPlans Surpyval.OtherMeasuresLeastRule Surpyval.OtherMeasuresBases

namespace Surpyval.OtherMeasuresLeastPivot

/-! ## Matched members -/

/-- The member for the ages `u + b z` that is matched to `θ` for the `z`. -/
def matched (u b : ℝ) (θ : ℝ × ℝ) : ℝ × ℝ := (u + b * θ.1, b * θ.2)

lemma matched_inj (u : ℝ) {b : ℝ} (hb : 0 < b) : Function.Injective (matched u b) := fun θ θ' e => by
  have e1 := congrArg Prod.fst e
  have e2 := congrArg Prod.snd e
  simp only [matched] at e1 e2
  exact Prod.ext (mul_left_cancel₀ hb.ne' (add_left_cancel e1)) (mul_left_cancel₀ hb.ne' e2)

/-- The member matched to it has the same chances. -/
lemma placed_matched (K : Law) (u : ℝ) {b : ℝ} (hb : 0 < b) (θ : ℝ × ℝ) (z : ℝ) : placed K (matched u b θ) (u + b * z) = placed K θ z := by
  unfold placed matched
  rw [show u + b * z - (u + b * θ.1) = b * (z - θ.1) by ring, mul_div_mul_left _ _ hb.ne']

lemma spread_matched (u : ℝ) {b : ℝ} (hb : 0 < b) (θ : ℝ × ℝ) : matched u b θ ∈ Spread ↔ θ ∈ Spread := by
  simp only [Spread, matched, mem_ofPred_eq]; exact mul_pos_iff_of_pos_left hb

lemma matched_onto (u : ℝ) {b : ℝ} (hb : 0 < b) (θ : ℝ × ℝ) : ∃ θ', matched u b θ' = θ := ⟨((θ.1 - u) / b, θ.2 / b), by
  unfold matched; ext <;> simp only <;> field_simp; ring⟩

/-! ## Any plot -/

section Rule
variable {ι : Type*}

/-- A rule that says which rows are points, and with what chances and weights, from the ages and from which rows failed. -/
abbrev LeastRule (ι : Type*) := (ι → ℝ) → (ι → Prop) → Finset ι × (ι → ℝ) × (ι → ℝ)

/-- It looks at the order of the ages alone. -/
def LeastRule.ByOrder (rule : LeastRule ι) : Prop := ∀ (x y : ι → ℝ) (F : ι → Prop), (∀ i j, x i < x j ↔ y i < y j) → rule x F = rule y F

/-- The sum of squares of the member `θ`, over the points that the rule gives. -/
noncomputable def ruleLoss (K : Law) (rule : LeastRule ι) (F : ι → Prop) (x : ι → ℝ) (θ : ℝ × ℝ) : ℝ := ∑ i ∈ (rule x F).1, (rule x F).2.2 i * (placed K θ (x i) - (rule x F).2.1 i) ^ 2

/-- The best answers. -/
def bestAnswers (K : Law) (rule : LeastRule ι) (F : ι → Prop) (x : ι → ℝ) : Set (ℝ × ℝ) := {θ | θ ∈ Spread ∧ ∀ θ' ∈ Spread, ruleLoss K rule F x θ ≤ ruleLoss K rule F x θ'}

lemma ruleLoss_matched (K : Law) {rule : LeastRule ι} (hr : rule.ByOrder) (F : ι → Prop) (u : ℝ) {b : ℝ} (hb : 0 < b) (z : ι → ℝ) (θ : ℝ × ℝ) :
    ruleLoss K rule F (fun i => u + b * z i) (matched u b θ) = ruleLoss K rule F z θ := by
  have e : rule (fun i => u + b * z i) F = rule z F := hr _ _ F fun i j => ⟨fun h => lt_of_mul_lt_mul_left (by linarith) hb.le, fun h => by linarith [mul_lt_mul_of_pos_left h hb]⟩
  unfold ruleLoss
  rw [e]
  exact Finset.sum_congr rfl fun i _ => by rw [placed_matched K u hb]

/-- **Theorem 32** of other_measures.rst, the first claim. The chances and the weights depend on the order of the rows and on which of them failed, and on nothing else. Then the best answers for the ages `u + b z` are `(u + b U, b B)` for the
best answers `(U, B)` for the `z`: there are none for the one exactly if there are none for the other, and as many. -/
theorem best_answers_move (K : Law) {rule : LeastRule ι} (hr : rule.ByOrder) (F : ι → Prop) (u : ℝ) {b : ℝ} (hb : 0 < b) (z : ι → ℝ) :
    bestAnswers K rule F (fun i => u + b * z i) = matched u b '' bestAnswers K rule F z ∧ ((bestAnswers K rule F fun i => u + b * z i) = ∅ ↔ bestAnswers K rule F z = ∅) ∧
      (bestAnswers K rule F fun i => u + b * z i).encard = (bestAnswers K rule F z).encard := by
  have e : bestAnswers K rule F (fun i => u + b * z i) = matched u b '' bestAnswers K rule F z := by
    ext θ
    obtain ⟨θ, rfl⟩ := matched_onto u hb θ
    rw [(matched_inj u hb).mem_set_image]
    unfold bestAnswers
    simp only [mem_ofPred_eq, spread_matched u hb, ruleLoss_matched K hr F u hb]
    refine and_congr_right fun _ => ⟨fun h θ' h' => ?_, fun h θ' h' => ?_⟩
    · rw [← ruleLoss_matched K hr F u hb z θ']; exact h _ ((spread_matched u hb θ').2 h')
    · obtain ⟨θ', rfl⟩ := matched_onto u hb θ'
      rw [ruleLoss_matched K hr F u hb]; exact h _ ((spread_matched u hb θ').1 h')
  exact ⟨e, by rw [e, image_eq_empty], by rw [e, (matched_inj u hb).encard_image]⟩

end Rule

/-! ## Different ages in order -/

variable {k : ℕ}

/-- The sum of squares over `k` points at the ages `y`, with the weights `w` and the chances `p`. -/
noncomputable def ageLoss (K : Law) (w p : Fin k → ℝ) (y : Fin k → ℝ) (θ : ℝ × ℝ) : ℝ := squares w p fun i => placed K θ (y i)

/-- Ages in order, no two the same. -/
def Up (k : ℕ) : Set (Fin k → ℝ) := {y | StrictMono y}

lemma up_meas : MeasurableSet (Up k) := by
  have : Up k = ⋂ (i : Fin k) (j : Fin k) (_ : i < j), {y | y i < y j} := by
    ext y; simp only [Up, StrictMono, mem_ofPred_eq, mem_iInter]
  rw [this]
  exact .iInter fun i => .iInter fun j => .iInter fun _ => measurableSet_lt (measurable_pi_apply i) (measurable_pi_apply j)

lemma placed_member (K : Law) (y : Fin k → ℝ) {θ : ℝ × ℝ} (h : θ ∈ Spread) : (fun i => placed K θ (y i)) = fun i => K.F (1 / θ.2 * y i - θ.1 / θ.2) := by
  have : θ.2 ≠ 0 := ne_of_gt h
  funext i; unfold placed; congr 1; field_simp

/-- **Best answers cannot run off**: where the chances are not all the same and the first is above 0, members whose sum goes to the lowest it can be go to a member, on a part of the sequence. A flat law and a step are beaten. -/
lemma least_attained (K : Law) {w p : Fin k → ℝ} (hP : Plotted w p) {i j : Fin k} (hij : p i ≠ p j) (pos : ∀ l, 0 < p l) {y : Fin k → ℝ} (hy : y ∈ Up k) {θ : ℕ → ℝ × ℝ} (hθ : ∀ n, θ n ∈ Spread) {l : ℝ}
    (low : ∀ θ' ∈ Spread, l ≤ ageLoss K w p y θ') (lim : Tendsto (fun n => ageLoss K w p y (θ n)) atTop (𝓝 l)) : ∃ θ₀ ∈ Spread, ∃ φ : ℕ → ℕ, StrictMono φ ∧ Tendsto (θ ∘ φ) atTop (𝓝 θ₀) := by
  have hM := members_span K hy
  have mem : ∀ n, (fun i => placed K (θ n) (y i)) ∈ members K y := fun n => ⟨_, _, one_div_pos.2 (hθ n), placed_member K y (hθ n)⟩
  have low' : ∀ v ∈ members K y, l ≤ squares w p v := by
    rintro v ⟨a, b, hb, rfl⟩
    have := low (a / b, 1 / b) (one_div_pos.2 hb)
    rw [ageLoss, placed_member K y (show (a / b, 1 / b) ∈ Spread from one_div_pos.2 hb)] at this
    simp only [one_div_one_div] at this
    rwa [show a / b / (1 / b) = a by field_simp] at this
  -- a limit of the chances
  obtain ⟨v, -, φ, hφ, t⟩ := (isCompact_Icc (a := (0 : Fin k → ℝ)) (b := 1)).isSeqCompact fun n => (⟨fun i => (K.F_pos _).le, fun i => (OtherMeasuresSquaresFamilies.F_lt_one K _).le⟩ : (fun i => placed K (θ n) (y i)) ∈ Icc (0 : Fin k → ℝ) 1)
  have sv : squares w p v = l := tendsto_nhds_unique ((squares_continuous w p).continuousAt.tendsto.comp t) (lim.comp hφ.tendsto_atTop)
  have cl : v ∈ closure (members K y) := mem_closure_of_tendsto t (.of_forall fun n => mem _)
  -- it is a member
  have vm : v ∈ members K y := by
    rcases hM.ends v cl with h | ⟨c, -, rfl⟩ | ⟨j', q, -, rfl⟩
    · exact h
    · obtain ⟨u, hu, lt⟩ := beats_flat hM hP hij
      exact absurd (low' u hu) (sv ▸ lt c).not_ge
    · have h : (∃ i < j', 0 < p i) ∨ (∀ i, j' ≤ i) ∧ ∃ i, j' < i := by
        by_cases a : ∃ i, i < j'
        · obtain ⟨i, hi⟩ := a; exact Or.inl ⟨i, hi, pos i⟩
        · push Not at a
          refine Or.inr ⟨a, ?_⟩
          by_contra b
          push Not at b
          have : ∀ i, i = j' := fun i => le_antisymm (b i) (a i)
          exact hij (by rw [this i, this j])
      obtain ⟨u, hu, lt⟩ := beats_step hM hP (pos j') h q
      exact absurd (low' u hu) (sv ▸ lt).not_ge
  obtain ⟨a, b, hb, rfl⟩ := vm
  have at_ : ∀ i, Tendsto (fun n => (y i - (θ (φ n)).1) / (θ (φ n)).2) atTop (𝓝 (b * y i - a)) := fun i => back K (tendsto_pi_nhds.1 t i)
  -- two ages give the member
  obtain ⟨i, j, lt⟩ : ∃ i j : Fin k, i < j := by
    rcases lt_or_gt_of_ne (fun e => hij (by rw [e]) : i ≠ j) with h | h
    · exact ⟨i, j, h⟩
    · exact ⟨j, i, h⟩
  have d : 0 < y j - y i := sub_pos.2 (hy lt)
  have s : Tendsto (fun n => (θ (φ n)).2) atTop (𝓝 (1 / b)) := by
    have q : Tendsto (fun n => 1 / (θ (φ n)).2) atTop (𝓝 b) := by
      have := ((at_ j).sub (at_ i)).div_const (y j - y i)
      rw [show (b * y j - a - (b * y i - a)) / (y j - y i) = b by field_simp; ring] at this
      exact this.congr fun n => by rw [← sub_div]; field_simp; ring
    have := q.inv₀ hb.ne'
    simpa using this
  have m : Tendsto (fun n => (θ (φ n)).1) atTop (𝓝 (a / b)) := by
    have := (s.mul (at_ i)).const_sub (y i)
    rw [show y i - 1 / b * (b * y i - a) = a / b by field_simp; ring] at this
    refine this.congr fun n => ?_
    have : (θ (φ n)).2 ≠ 0 := ne_of_gt (hθ _)
    field_simp; ring
  exact ⟨(a / b, 1 / b), one_div_pos.2 hb, φ, hφ, m.prodMk_nhds s⟩

lemma spread_dense : ∀ θ ∈ Spread, ∀ ε > 0, ∃ θ' ∈ Spread, Rational θ' ∧ θ'.1 ≤ θ.1 ∧ θ'.2 ≤ θ.2 ∧ dist θ' θ < ε := fun θ hθ ε hε => by
  have h : 0 < θ.2 := hθ
  obtain ⟨q1, a1, a2⟩ := exists_rat_btwn (show θ.1 - ε < θ.1 by linarith)
  obtain ⟨q2, b1, b2⟩ := exists_rat_btwn (show max (θ.2 - ε) 0 < θ.2 from max_lt (by linarith) h)
  refine ⟨((q1 : ℝ), (q2 : ℝ)), (le_max_right _ _).trans_lt b1, ⟨(q1, q2), rfl⟩, a2.le, b2.le, ?_⟩
  rw [Prod.dist_eq, max_lt_iff, Real.dist_eq, Real.dist_eq, abs_lt, abs_lt]
  have := (le_max_left (θ.2 - ε) 0).trans_lt b1
  exact ⟨⟨by simp only; linarith, by simp only; linarith⟩, ⟨by simp only; linarith, by simp only; linarith⟩⟩

/-- What the rule of the least spread asks for is so. -/
theorem least_chooses (K : Law) {w p : Fin k → ℝ} (hP : Plotted w p) {i j : Fin k} (hij : p i ≠ p j) (pos : ∀ l, 0 < p l) : Chooses (ageLoss K w p) Spread (Up k) where
  some := ⟨(0, 1), by simp [Spread]⟩
  low y θ := by unfold ageLoss squares; exact Finset.sum_nonneg fun i _ => mul_nonneg (hP.heavy i).le (sq_nonneg _)
  cont y _ := by
    unfold ageLoss squares
    exact continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (((placed_cont K (y i)).sub continuousOn_const).pow 2)
  meas θ _ := by
    have : Continuous fun y => ageLoss K w p y θ := by
      unfold ageLoss squares placed
      have := F_cont K
      fun_prop
    exact this.measurable
  dense := spread_dense
  attain _ hy _ hθ _ low lim := least_attained K hP hij pos hy hθ low lim

/-! ## The rule moves with the ages -/

lemma ageLoss_matched (K : Law) (w p : Fin k → ℝ) (u : ℝ) {b : ℝ} (hb : 0 < b) (y : Fin k → ℝ) (θ : ℝ × ℝ) : ageLoss K w p (fun i => u + b * y i) (matched u b θ) = ageLoss K w p y θ := by
  unfold ageLoss; congr 1; funext i; exact placed_matched K u hb θ (y i)

/-- For any sum, not of squares alone: if matched members are in the same order on the matched data, the answer that the rule picks moves with the ages. -/
theorem pick_moves {S : (Fin k → ℝ) → ℝ × ℝ → ℝ} {A : Set (ℝ × ℝ)} {D : Set (Fin k → ℝ)} (h : Chooses S A D) {u b : ℝ} (hb : 0 < b) {y : Fin k → ℝ} (hy : y ∈ D) (hA : ∀ θ, matched u b θ ∈ A ↔ θ ∈ A)
    (same : ∀ θ ∈ A, ∀ θ' ∈ A, S (fun i => u + b * y i) (matched u b θ) ≤ S (fun i => u + b * y i) (matched u b θ') ↔ S y θ ≤ S y θ') : pick S A (fun i => u + b * y i) = matched u b (pick S A y) := by
  have best : ∀ θ, BestAt S A (fun i => u + b * y i) (matched u b θ) ↔ BestAt S A y θ := fun θ => by
    unfold BestAt
    rw [hA]
    refine and_congr_right fun hθ => ⟨fun k θ' h' => (same θ hθ θ' h').1 (k _ ((hA θ').2 h')), fun k θ' h' => ?_⟩
    obtain ⟨θ', rfl⟩ := matched_onto u hb θ'
    exact (same θ hθ θ' ((hA θ').1 h')).2 (k θ' ((hA θ').1 h'))
  have s := pick_spec h hy
  refine pick_eq ⟨(best _).2 s.1, fun θ' h' => ?_⟩
  obtain ⟨θ', rfl⟩ := matched_onto u hb θ'
  rcases s.2 θ' ((best θ').1 h') with k | k
  · exact Or.inl (mul_lt_mul_of_pos_left k hb)
  · exact Or.inr ⟨by simp only [matched, k.1], by simp only [matched]; linarith [mul_le_mul_of_nonneg_left k.2 hb.le]⟩

/-! ## The three plans -/

variable {n : ℕ} [NeZero n] {V : Type*} {P : Plan n V}

/-- The different ages of a sample: every stage of a plan has one, that of its failure. A unit taken off then is at the same age. -/
noncomputable def stageAges (P : Plan n V) (z : Fin n → ℝ) (v : V) (j : Fin P.stages) : ℝ := P.age z v j

lemma stages_up {z : Fin n → ℝ} (hz : z ∈ Apart n) (v : V) : stageAges P z v ∈ Up P.stages := fun _ j hij => Plan.age_lt hz v hij j.2

lemma stages_move (z : Fin n → ℝ) (v : V) (u : ℝ) {b : ℝ} (hb : 0 < b) : stageAges P (fun i => u + b * z i) v = fun j => u + b * stageAges P z v j := funext fun _ => Plan.age_move z v _ u hb

/-- What is plotted at the stages of a plan: chances that rise, from above 0 to below 1, set beforehand, and weights above 0. There are two stages or more. -/
structure Heights (P : Plan n V) (w p : Fin P.stages → ℝ) : Prop where
  heavy : ∀ i, 0 < w i
  rises : StrictMono p
  low : ∀ i, 0 < p i
  high : ∀ i, p i < 1
  two : 2 ≤ P.stages

/-- The Nelson-Aalen chance at the stage `j`, `1 - e ^ (- ∑ 1 / Y)` over the stages up to it, with the `Y` on test at each, `n` less the failures before and the units taken away. -/
noncomputable def planChance (P : Plan n V) (j : Fin P.stages) : ℝ := 1 - exp (-∑ i ∈ Finset.range (j + 1), 1 / ((n - i - ∑ l ∈ Finset.range i, P.away l : ℕ) : ℝ))

/-- They are such chances, with the weight 1 for each age. -/
theorem plan_heights (h : 2 ≤ P.stages) : Heights P (fun _ => 1) (planChance P) := by
  have on : ∀ i < P.stages, (0:ℝ) < ((n - i - ∑ l ∈ Finset.range i, P.away l : ℕ) : ℝ) := fun i hi => by
    have a := P.enough
    have b : ∑ l ∈ Finset.range i, P.away l ≤ ∑ l ∈ Finset.range P.stages, P.away l := Finset.sum_le_sum_of_subset (Finset.range_mono hi.le)
    exact_mod_cast (show 0 < n - i - ∑ l ∈ Finset.range i, P.away l by omega)
  have pos : ∀ (i j : ℕ), i < j → j ≤ P.stages → 0 < ∑ l ∈ Finset.Ico i j, 1 / ((n - l - ∑ m ∈ Finset.range l, P.away m : ℕ) : ℝ) := fun i j hij hj =>
    Finset.sum_pos (fun l hl => one_div_pos.2 (on l ((Finset.mem_Ico.1 hl).2.trans_le hj))) ⟨i, Finset.mem_Ico.2 ⟨le_rfl, hij⟩⟩
  refine ⟨fun _ => one_pos, fun i j hij => ?_, fun j => ?_, fun j => by unfold planChance; linarith [exp_pos (-∑ i ∈ Finset.range ((j:ℕ) + 1), 1 / ((n - i - ∑ l ∈ Finset.range i, P.away l : ℕ) : ℝ))], h⟩
  · have hij' : (i:ℕ) < j := hij
    have a := pos (i + 1) (j + 1) (by omega) j.2
    have b := Finset.sum_range_add_sum_Ico (fun l => 1 / ((n - l - ∑ m ∈ Finset.range l, P.away m : ℕ) : ℝ)) (show (i:ℕ) + 1 ≤ j + 1 by omega)
    unfold planChance
    rw [← b]
    have := exp_lt_exp.2 (show -(∑ l ∈ Finset.range ((i:ℕ) + 1), 1 / ((n - l - ∑ m ∈ Finset.range l, P.away m : ℕ) : ℝ) + ∑ l ∈ Finset.Ico ((i:ℕ) + 1) (j + 1), 1 / ((n - l - ∑ m ∈ Finset.range l, P.away m : ℕ) : ℝ)) <
      -∑ l ∈ Finset.range ((i:ℕ) + 1), 1 / ((n - l - ∑ m ∈ Finset.range l, P.away m : ℕ) : ℝ) by linarith)
    linarith
  · have a := pos 0 (j + 1) (by omega) j.2
    rw [← Finset.range_eq_Ico] at a
    unfold planChance
    linarith [exp_lt_one_iff.2 (neg_neg_of_pos a)]

variable {w p : Fin P.stages → ℝ}

lemma Heights.plotted (h : Heights P w p) : Plotted w p := ⟨h.heavy, h.rises.monotone, fun i => (h.low i).le, h.high⟩

lemma Heights.chooses (h : Heights P w p) (K : Law) : Chooses (ageLoss K w p) Spread (Up P.stages) :=
  least_chooses K h.plotted (i := ⟨0, by have := h.two; omega⟩) (j := ⟨1, by have := h.two; omega⟩) (h.rises (by simp [Fin.lt_def])).ne h.low

/-- **Theorem 32** of other_measures.rst: for the three plans, with two failures or more, there always is a best answer. The best answers are a closed and bounded set, and just one of them has the least spread and of those with it the least place. -/
theorem plan_best_exists (K : Law) (h : Heights P w p) {z : Fin n → ℝ} (hz : z ∈ Apart n) (v : V) :
    (∃ θ, BestAt (ageLoss K w p) Spread (stageAges P z v) θ) ∧ IsCompact {θ | BestAt (ageLoss K w p) Spread (stageAges P z v) θ} ∧ ∃! θ, LeastBest (ageLoss K w p) Spread (stageAges P z v) θ :=
  ⟨best_exists (h.chooses K) (stages_up hz v), best_compact (h.chooses K) (stages_up hz v), by
    obtain ⟨θ, hθ⟩ := least_exists (h.chooses K) (stages_up hz v); exact ⟨θ, hθ, fun θ' h' => h'.only hθ⟩⟩

/-- The place and the spread that the rule picks. -/
noncomputable def leastPlace (K : Law) (P : Plan n V) (w p : Fin P.stages → ℝ) (z : Fin n → ℝ) (v : V) : ℝ := (pick (ageLoss K w p) Spread (stageAges P z v)).1
noncomputable def leastSpread (K : Law) (P : Plan n V) (w p : Fin P.stages → ℝ) (z : Fin n → ℝ) (v : V) : ℝ := (pick (ageLoss K w p) Spread (stageAges P z v)).2

lemma indicator_through {D : Set (Fin n → ℝ)} (hD : MeasurableSet D) {E : Set (Fin k → ℝ)} {g : (Fin n → ℝ) → Fin k → ℝ} (hg : Measurable g) (into : ∀ z ∈ D, g z ∈ E) {f : (Fin k → ℝ) → ℝ} (hf : Measurable (E.indicator f)) :
    Measurable (D.indicator fun z => f (g z)) := by
  have : (D.indicator fun z => f (g z)) = D.indicator fun z => E.indicator f (g z) := by
    funext z; by_cases h : z ∈ D
    · simp only [indicator_of_mem h, indicator_of_mem (into z h)]
    · simp only [indicator_of_notMem h]
  rw [this]; exact (hf.comp hg).indicator hD

/-- They move with the ages. -/
theorem least_moves (K : Law) (h : Heights P w p) : Moves (Apart n) (leastPlace K P w p) (leastSpread K P w p) := by
  have ch := h.chooses K
  have mv : ∀ z ∈ Apart n, ∀ v u, ∀ b > 0, pick (ageLoss K w p) Spread (stageAges P (fun i => u + b * z i) v) = matched u b (pick (ageLoss K w p) Spread (stageAges P z v)) := fun z hz v u b hb => by
    rw [stages_move z v u hb]
    exact pick_moves ch hb (stages_up hz v) (spread_matched u hb) fun θ _ θ' _ => by rw [ageLoss_matched K w p u hb, ageLoss_matched K w p u hb]
  have mg : ∀ v, Measurable fun z => stageAges P z v := fun v => measurable_pi_iff.2 fun j => P.age_meas v j
  obtain ⟨m2, m1⟩ := pick_meas ch up_meas
  refine ⟨fun z hz u b hb => apart_move hz u hb, fun z hz v u b hb => ?_, fun z hz v u b hb => ?_, fun z hz v => (pick_spec ch (stages_up hz v)).1.1, fun v => ?_, fun v => ?_⟩
  · unfold leastPlace; rw [mv z hz v u b hb]; rfl
  · unfold leastSpread; rw [mv z hz v u b hb]; rfl
  · exact indicator_through apart_meas (mg v) (fun z hz => stages_up hz v) m1
  · exact indicator_through apart_meas (mg v) (fun z hz => stages_up hz v) m2

/-- **Theorem 32** of other_measures.rst. For the three plans, with two failures or more, let `(uHat, bHat)` be the best least-squares answer, and of several that with the least `bHat`. Then the three ratios of Theorem 27 have laws free of the truth
(`ratios_of_standard` with `least_moves`), and its intervals are exact for them. -/
theorem least_exact [MeasurableSpace V] [Countable V] [MeasurableSingletonClass V] {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {draw : Measure V} (K : Law) (h : Heights P w p) :
    Exact (baseOf K) draw Pr (leastPlace K P w p) (leastSpread K P w p) := exact_of_moves (base_ac K) (least_moves K h)

end Surpyval.OtherMeasuresLeastPivot

#print axioms Surpyval.OtherMeasuresLeastPivot.best_answers_move
#print axioms Surpyval.OtherMeasuresLeastPivot.plan_heights
#print axioms Surpyval.OtherMeasuresLeastPivot.plan_best_exists
#print axioms Surpyval.OtherMeasuresLeastPivot.pick_moves
#print axioms Surpyval.OtherMeasuresLeastPivot.least_moves
#print axioms Surpyval.OtherMeasuresLeastPivot.least_exact
