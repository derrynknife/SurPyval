import SurpyvalProofs.OtherMeasuresLeastPivot

/-!
# The pivot for least squares: the Exponential and the Rayleigh

`docs/proofs/other_measures.rst`, Theorem 32, "For the Exponential and the Rayleigh the same holds with `b` alone, by Theorem 26". A member is its spread `s`, and is written `(0, s)` here so that the rule of `OtherMeasuresLeastRule` can be used as it is.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory
open Surpyval.OtherMeasuresSquares Surpyval.OtherMeasuresTruth Surpyval.OtherMeasuresLeastTruth Surpyval.OtherMeasuresPivotLaw Surpyval.OtherMeasuresPlans Surpyval.OtherMeasuresLeastRule Surpyval.OtherMeasuresBases Surpyval.OtherMeasuresLeastPivot

namespace Surpyval.OtherMeasuresLeastPivotRay

variable {k : ℕ} {Φ : ℝ → ℝ}

/-- A law of a life with a chance of failure that starts at 0, rises without jumps, is below 1 and goes to 1. -/
structure Life (Φ : ℝ → ℝ) : Prop extends FromZero Φ where
  below : ∀ z, Φ z < 1
  top : Tendsto Φ atTop (𝓝 1)

theorem exponential_life : Life exponential where
  toFromZero := exponential_from_zero
  below z := by unfold exponential; linarith [exp_pos (-max z 0)]
  top := by
    have : Tendsto (fun z : ℝ => 1 - exp (-max z 0)) atTop (𝓝 (1 - 0)) :=
      (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_atTop_mono (fun z => le_max_left z 0) tendsto_id)).const_sub 1
    rw [sub_zero] at this; exact this

theorem rayleigh_life : Life rayleigh where
  toFromZero := rayleigh_from_zero
  below z := by unfold rayleigh; linarith [exp_pos (-(max z 0) ^ 2 / 2)]
  top := by
    have a : Tendsto (fun z : ℝ => (max z 0) ^ 2 / 2) atTop atTop :=
      ((tendsto_pow_atTop two_ne_zero).comp (tendsto_atTop_mono (fun z => le_max_left z 0) tendsto_id)).atTop_div_const two_pos
    have : Tendsto (fun z : ℝ => 1 - exp (-(max z 0) ^ 2 / 2)) atTop (𝓝 (1 - 0)) :=
      ((tendsto_exp_neg_atTop_nhds_zero.comp a).congr fun z => by simp only [Function.comp_apply, neg_div]).const_sub 1
    rw [sub_zero] at this; exact this

/-- The members, as (0, spread). -/
def Ray : Set (ℝ × ℝ) := {θ | θ.1 = 0 ∧ 0 < θ.2}

/-- The sum of squares over `k` points at the ages `y`. -/
noncomputable def rayLoss (Φ : ℝ → ℝ) (w p : Fin k → ℝ) (y : Fin k → ℝ) (θ : ℝ × ℝ) : ℝ := squares w p fun i => stretched Φ θ.2 (y i)

/-- Ages in order and above 0. -/
def UpAbove (k : ℕ) : Set (Fin k → ℝ) := Up k ∩ {y | ∀ i, 0 < y i}

lemma upAbove_meas : MeasurableSet (UpAbove k) := up_meas.inter (by
  have : {y : Fin k → ℝ | ∀ i, 0 < y i} = ⋂ i, {y | 0 < y i} := by ext; simp
  rw [this]; exact .iInter fun i => measurableSet_lt measurable_const (measurable_pi_apply i))

lemma squares_lt {w p v v' : Fin k → ℝ} (hw : ∀ i, 0 < w i) (i0 : Fin k) (h : ∀ i, (v i - p i) ^ 2 < (v' i - p i) ^ 2) : squares w p v < squares w p v' :=
  Finset.sum_lt_sum_of_nonempty ⟨i0, Finset.mem_univ _⟩ fun i _ => mul_lt_mul_of_pos_left (h i) (hw i)

/-- **Theorem 26** of other_measures.rst for chances above 0, and that best answers cannot run off: some member is better than what the members go to as the spread goes to infinity, the chance 0 at each age, and than what they go to as it goes to 0, the
chance 1. -/
lemma ray_attained (hΦ : Life Φ) {w p : Fin k → ℝ} (hP : Plotted w p) (pos : ∀ l, 0 < p l) (i0 : Fin k) {y : Fin k → ℝ} (hy : y ∈ UpAbove k) {θ : ℕ → ℝ × ℝ} (hθ : ∀ n, θ n ∈ Ray) {l : ℝ}
    (low : ∀ θ' ∈ Ray, l ≤ rayLoss Φ w p y θ') (lim : Tendsto (fun n => rayLoss Φ w p y (θ n)) atTop (𝓝 l)) : ∃ θ₀ ∈ Ray, ∃ φ : ℕ → ℕ, StrictMono φ ∧ Tendsto (θ ∘ φ) atTop (𝓝 θ₀) := by
  have zero : Φ 0 = 0 := hΦ.zero 0 le_rfl
  have above : ∀ z, 0 < z → 0 < Φ z := fun z hz => zero ▸ hΦ.strict 0 z le_rfl hz
  have far : ∀ i, Tendsto (fun s => Φ (y i / s)) atTop (𝓝 0) := fun i => by
    have := (hΦ.cont.tendsto 0).comp (tendsto_const_nhds.div_atTop tendsto_id : Tendsto (fun s : ℝ => y i / s) atTop (𝓝 0))
    rwa [zero] at this
  have near : ∀ i, Tendsto (fun s => Φ (y i / s)) (𝓝[>] 0) (𝓝 1) := fun i => by
    refine hΦ.top.comp ?_
    have : Tendsto (fun s : ℝ => y i * s⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero.const_mul_atTop (hy.2 i)
    exact this.congr fun s => (div_eq_mul_inv _ _).symm
  -- better than the chance 0
  have b0 : l < squares w p fun _ => 0 := by
    have : ∀ᶠ s in atTop, ∀ i, Φ (y i / s) < 2 * p i := eventually_all.2 fun i => (far i).eventually_lt_const (by linarith [pos i])
    obtain ⟨s, h1, h2⟩ := (this.and (eventually_gt_atTop 0)).exists
    refine (low (0, s) ⟨rfl, h2⟩).trans_lt (squares_lt hP.heavy i0 fun i => ?_)
    have a := above _ (div_pos (hy.2 i) h2)
    have b := h1 i
    simp only [stretched]; nlinarith
  -- and than the chance 1
  have b1 : l < squares w p fun _ => 1 := by
    have : ∀ᶠ s in 𝓝[>] (0:ℝ), ∀ i, 2 * p i - 1 < Φ (y i / s) := eventually_all.2 fun i => (near i).eventually_const_lt (by linarith [hP.high i])
    obtain ⟨s, h1, h2⟩ := (this.and self_mem_nhdsWithin).exists
    refine (low (0, s) ⟨rfl, h2⟩).trans_lt (squares_lt hP.heavy i0 fun i => ?_)
    have a := hΦ.below (y i / s)
    have b := h1 i
    simp only [stretched]; nlinarith
  -- the spreads, on a scale from 0 to 1
  have sp : ∀ n, 0 < (θ n).2 := fun n => (hθ n).2
  obtain ⟨x, hx, φ, hφ, t⟩ := (isCompact_Icc (a := (0:ℝ)) (b := 1)).isSeqCompact fun n => (⟨by have := sp n; positivity, by have := sp n; rw [div_le_one (by linarith)]; linarith⟩ : (θ n).2 / (1 + (θ n).2) ∈ Icc (0:ℝ) 1)
  have lim' := lim.comp hφ.tendsto_atTop
  have back : ∀ n, (θ n).2 = (θ n).2 / (1 + (θ n).2) / (1 - (θ n).2 / (1 + (θ n).2)) := fun n => by have := sp n; field_simp; ring
  have x0 : 0 < x := by
    refine lt_of_le_of_ne hx.1 fun e => ?_
    have s0 : Tendsto (fun n => (θ (φ n)).2) atTop (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, .of_forall fun n => sp _⟩
      have := t.div (t.const_sub 1) (by rw [← e]; norm_num)
      rw [← e, zero_div] at this
      exact this.congr fun n => (back _).symm
    have : Tendsto (fun n => rayLoss Φ w p y (θ (φ n))) atTop (𝓝 (squares w p fun _ => 1)) :=
      (squares_continuous w p).continuousAt.tendsto.comp (tendsto_pi_nhds.2 fun i => (near i).comp s0)
    exact b1.ne (tendsto_nhds_unique lim' this)
  have x1 : x < 1 := by
    refine lt_of_le_of_ne hx.2 fun e => ?_
    have s0 : Tendsto (fun n => (θ (φ n)).2) atTop atTop := by
      have d : Tendsto (fun n => 1 - (θ (φ n)).2 / (1 + (θ (φ n)).2)) atTop (𝓝[>] 0) := by
        refine tendsto_nhdsWithin_iff.2 ⟨by simpa [e] using t.const_sub 1, .of_forall fun n => ?_⟩
        have := sp (φ n)
        rw [mem_Ioi, sub_pos, div_lt_one (by linarith)]; linarith
      have := t.pos_mul_atTop x0 (tendsto_inv_nhdsGT_zero.comp d)
      exact this.congr fun n => by simp only [Function.comp_apply]; rw [← div_eq_mul_inv]; exact (back _).symm
    have : Tendsto (fun n => rayLoss Φ w p y (θ (φ n))) atTop (𝓝 (squares w p fun _ => 0)) :=
      (squares_continuous w p).continuousAt.tendsto.comp (tendsto_pi_nhds.2 fun i => (far i).comp s0)
    exact b0.ne (tendsto_nhds_unique lim' this)
  have s : Tendsto (fun n => (θ (φ n)).2) atTop (𝓝 (x / (1 - x))) := (t.div (t.const_sub 1) (by linarith)).congr fun n => (back _).symm
  exact ⟨(0, x / (1 - x)), ⟨rfl, div_pos x0 (by linarith)⟩, φ, hφ, ((tendsto_const_nhds (x := (0:ℝ))).congr fun n => (hθ (φ n)).1.symm).prodMk_nhds s⟩

theorem ray_chooses (hΦ : Life Φ) {w p : Fin k → ℝ} (hP : Plotted w p) (pos : ∀ l, 0 < p l) (i0 : Fin k) : Chooses (rayLoss Φ w p) Ray (UpAbove k) where
  some := ⟨(0, 1), rfl, one_pos⟩
  low y θ := by unfold rayLoss squares; exact Finset.sum_nonneg fun i _ => mul_nonneg (hP.heavy i).le (sq_nonneg _)
  cont y _ := by
    unfold rayLoss squares stretched
    refine continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (((hΦ.cont.comp_continuousOn ?_).sub continuousOn_const).pow 2)
    exact continuousOn_const.div continuous_snd.continuousOn fun θ h => ne_of_gt h.2
  meas θ _ := by
    have : Continuous fun y => rayLoss Φ w p y θ := by
      unfold rayLoss squares stretched
      have := hΦ.cont
      fun_prop
    exact this.measurable
  dense θ hθ ε hε := by
    obtain ⟨h0, h⟩ := hθ
    obtain ⟨q2, b1, b2⟩ := exists_rat_btwn (show max (θ.2 - ε) 0 < θ.2 from max_lt (by linarith) h)
    refine ⟨(0, (q2 : ℝ)), ⟨rfl, (le_max_right _ _).trans_lt b1⟩, ⟨(0, q2), by simp⟩, h0.ge, b2.le, ?_⟩
    rw [Prod.dist_eq, max_lt_iff, Real.dist_eq, Real.dist_eq, abs_lt, abs_lt]
    have := (le_max_left (θ.2 - ε) 0).trans_lt b1
    exact ⟨⟨by simp only [h0]; linarith, by simp only [h0]; linarith⟩, ⟨by simp only; linarith, by simp only; linarith⟩⟩
  attain _ hy _ hθ _ low lim := ray_attained hΦ hP pos i0 hy hθ low lim

/-! ## The three plans -/

variable {n : ℕ} [NeZero n] {V : Type*} {P : Plan n V} {w p : Fin P.stages → ℝ}

lemma stages_above {z : Fin n → ℝ} (hz : z ∈ ApartAbove n) (v : V) : stageAges P z v ∈ UpAbove P.stages := ⟨stages_up hz.1 v, fun _ => hz.2 _⟩

lemma ray_matched {b : ℝ} (hb : 0 < b) (θ : ℝ × ℝ) : matched 0 b θ ∈ Ray ↔ θ ∈ Ray := by
  simp only [Ray, matched, mem_ofPred_eq, zero_add, mul_eq_zero, hb.ne', false_or]
  exact and_congr_right fun _ => mul_pos_iff_of_pos_left hb

lemma rayLoss_matched (Φ : ℝ → ℝ) (w p : Fin k → ℝ) {b : ℝ} (hb : 0 < b) (y : Fin k → ℝ) (θ : ℝ × ℝ) : rayLoss Φ w p (fun i => 0 + b * y i) (matched 0 b θ) = rayLoss Φ w p y θ := by
  unfold rayLoss; congr 1; funext i
  simp only [stretched, matched, zero_add]; rw [mul_div_mul_left _ _ hb.ne']

/-- **Theorem 32** of other_measures.rst for the Exponential and the Rayleigh: for the three plans there is a best answer, the best answers are a closed and bounded set, and one has the least spread. (One failure is enough for it: `Chooses` asks for one stage.) -/
theorem ray_plan_best_exists (hΦ : Life Φ) (h : Heights P w p) {z : Fin n → ℝ} (hz : z ∈ ApartAbove n) (v : V) :
    (∃ θ, BestAt (rayLoss Φ w p) Ray (stageAges P z v) θ) ∧ IsCompact {θ | BestAt (rayLoss Φ w p) Ray (stageAges P z v) θ} ∧ ∃! θ, LeastBest (rayLoss Φ w p) Ray (stageAges P z v) θ := by
  have ch := ray_chooses hΦ h.plotted h.low ⟨0, by have := h.two; omega⟩
  refine ⟨best_exists ch (stages_above hz v), best_compact ch (stages_above hz v), ?_⟩
  obtain ⟨θ, hθ⟩ := least_exists ch (stages_above hz v); exact ⟨θ, hθ, fun θ' h' => h'.only hθ⟩

/-- The spread that the rule picks. -/
noncomputable def rayLeast (Φ : ℝ → ℝ) (P : Plan n V) (w p : Fin P.stages → ℝ) (z : Fin n → ℝ) (v : V) : ℝ := (pick (rayLoss Φ w p) Ray (stageAges P z v)).2

/-- It is stretched with the ages. -/
theorem ray_least_stretches (hΦ : Life Φ) (h : Heights P w p) : Stretches (ApartAbove n) (rayLeast Φ P w p) := by
  have ch := ray_chooses hΦ h.plotted h.low ⟨0, by have := h.two; omega⟩
  refine ⟨fun z hz b hb => ⟨by simpa using apart_move hz.1 0 hb, fun i => mul_pos hb (hz.2 i)⟩, fun z hz v b hb => ?_, fun z hz v => (pick_spec ch (stages_above hz v)).1.1.2, fun v => ?_⟩
  · have e : (fun i => b * z i) = fun i => 0 + b * z i := by simp
    have : pick (rayLoss Φ w p) Ray (stageAges P (fun i => 0 + b * z i) v) = matched 0 b (pick (rayLoss Φ w p) Ray (stageAges P z v)) := by
      rw [stages_move z v 0 hb]
      exact pick_moves ch hb (stages_above hz v) (ray_matched hb) fun θ _ θ' _ => by rw [rayLoss_matched Φ w p hb, rayLoss_matched Φ w p hb]
    unfold rayLeast; rw [e, this]; rfl
  · exact indicator_through above_meas (measurable_pi_iff.2 fun j => P.age_meas v j) (fun z hz => stages_above hz v) (pick_meas ch upAbove_meas).1

open Classical in
/-- **Theorem 32** of other_measures.rst for the Exponential and the Rayleigh, the interval. `base` is the law of the `z`: `lifeBase 1 0` (`exponential_base`, `exponential_life`) or `lifeBase (1 / 2) (log 2 / 2)` (`rayleigh_base`, `rayleigh_life`). -/
theorem ray_least_exact [MeasurableSpace V] [Countable V] [MeasurableSingletonClass V] {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {draw : Measure V} (hΦ : Life Φ) (h : Heights P w p)
    {a c : ℝ} (ha : 0 < a) {m j : ℕ} (hj : j ≤ m + 1) {b : ℝ} (hb : 0 < b) {Y : Fin (m + 1) → Ω → Fin n → ℝ} {W : Fin (m + 1) → Ω → V} (h0 : Draws (lifeBase a c) draw Pr (Y 0) (W 0) 0 b)
    (hs : ∀ i : Fin m, Draws (lifeBase a c) draw Pr (Y i.succ) (W i.succ) 0 1) (ind : iIndepFun (fun i ω => (Y i ω, W i ω)) Pr) :
    Pr.real {ω | (Finset.univ.filter fun i : Fin m => rayLeast Φ P w p (Y i.succ ω) (W i.succ ω) ≤ rayLeast Φ P w p (Y 0 ω) (W 0 ω) / b).card < j} = j / (m + 1) :=
  exact_of_stretches (life_ac ha c) (life_above a c) (ray_least_stretches hΦ h) hj hb h0 hs ind

end Surpyval.OtherMeasuresLeastPivotRay

#print axioms Surpyval.OtherMeasuresLeastPivotRay.ray_plan_best_exists
#print axioms Surpyval.OtherMeasuresLeastPivotRay.ray_least_stretches
#print axioms Surpyval.OtherMeasuresLeastPivotRay.ray_least_exact
#print axioms Surpyval.OtherMeasuresLeastPivotRay.exponential_life
#print axioms Surpyval.OtherMeasuresLeastPivotRay.rayleigh_life
