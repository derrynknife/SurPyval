import SurpyvalProofs.CopulasStudentNone

/-!
# Theorem 9 (a) for rows of probabilities

`docs/proofs/copulas.rst`. The margins are held, so a row is of probabilities, and their scores move
with `nu`: the score of `u` is where the distribution function of the Student law with `nu` is `u`.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudent

open CopulasGauss (Score Out Shares power inside inside_nonneg inside_le measurable_inside near_one)
open CopulasAMH (Side)

variable {nu : ℝ}

/-! ## The distribution function and the scores -/

/-- The chance to be at most `z`. -/
noncomputable def below (nu z : ℝ) : ℝ := ∫ y in Iic z, dens nu y

lemma below_slope (h : 0 < nu) (x : ℝ) : HasDerivAt (below nu) (dens nu x) x := by
  have c := dens_cont h
  have d := intervalIntegral.integral_hasDerivAt_right (a := 0) (b := x)
    (c.intervalIntegrable _ _) c.stronglyMeasurable.stronglyMeasurableAtFilter c.continuousAt
  have e : below nu = fun x => below nu 0 + ∫ u in (0:ℝ)..x, dens nu u := by
    funext x
    have := intervalIntegral.integral_Iic_sub_Iic (μ := volume) (f := dens nu) (a := 0) (b := x)
      (dens_integrable h).integrableOn (dens_integrable h).integrableOn
    rw [below, ← this, below]; ring
  rw [e]; exact d.const_add _

lemma below_mono (h : 0 < nu) : StrictMono (below nu) :=
  strictMono_of_deriv_pos fun x => by rw [(below_slope h x).deriv]; exact dens_pos h x

lemma below_atBot (nu : ℝ) : Tendsto (below nu) atBot (𝓝 0) := tendsto_integral_Iic_zero tendsto_id

lemma below_atTop (h : 0 < nu) : Tendsto (below nu) atTop (𝓝 1) := by
  have := (aecover_Iic (μ := volume)
    (tendsto_id (α := ℝ) (x := atTop))).integral_tendsto_of_countably_generated (dens_integrable h)
  rwa [dens_whole h] at this

lemma below_mem (h : 0 < nu) (z : ℝ) : below nu z ∈ Ioo (0 : ℝ) 1 := by
  have a : 0 ≤ below nu (z - 1) := le_of_tendsto (below_atBot nu) (by
    filter_upwards [eventually_le_atBot (z - 1)] with y hy using (below_mono h).monotone hy)
  have b : below nu (z + 1) ≤ 1 := ge_of_tendsto (below_atTop h) (by
    filter_upwards [eventually_ge_atTop (z + 1)] with y hy using (below_mono h).monotone hy)
  exact ⟨a.trans_lt (below_mono h (by linarith)), (below_mono h (by linarith)).trans_le b⟩

/-- Every probability between 0 and 1 has a score. -/
lemma below_onto (h : 0 < nu) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : ∃ z, below nu z = u := by
  obtain ⟨a, ha⟩ := ((below_atBot nu).eventually_lt_const hu.1).exists
  obtain ⟨b, hb⟩ := ((below_atTop h).eventually_const_lt hu.2).exists
  have hab : a ≤ b := ((below_mono h).lt_iff_lt.mp (ha.trans hb)).le
  have c : ContinuousOn (below nu) (Icc a b) := fun x _ =>
    (below_slope h x).continuousAt.continuousWithinAt
  obtain ⟨z, -, hz⟩ := intermediate_value_Icc hab c ⟨ha.le, hb.le⟩
  exact ⟨z, hz⟩

/-- The score of a probability. -/
noncomputable def score (nu u : ℝ) : ℝ := Function.invFun (below nu) u

lemma score_spec (h : 0 < nu) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : below nu (score nu u) = u :=
  Function.invFun_eq (below_onto h hu)

/-- The score of an end of a range: minus infinity at 0, and infinity at 1. -/
noncomputable def ends (nu u : ℝ) : EReal := if u ≤ 0 then ⊥ else if 1 ≤ u then ⊤ else (score nu u : ℝ)

lemma ends_in {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : ends nu u = (score nu u : ℝ) := by
  rw [ends, ite_eq_right (not_le.mpr hu.1), ite_eq_right (not_le.mpr hu.2)]

lemma score_mono (h : 0 < nu) {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1)
    (huv : u < v) : score nu u < score nu v := by
  rw [← (below_mono h).lt_iff_lt, score_spec h hu, score_spec h hv]; exact huv

lemma ends_mono (h : 0 < nu) : StrictMonoOn (ends nu) (Icc 0 1) := by
  intro u hu v hv huv
  rcases hu.1.eq_or_lt with e | u0
  · have : ends nu u = ⊥ := ite_eq_left e.ge
    rw [this, bot_lt_iff_ne_bot, ends, ite_eq_right (not_le.mpr (e ▸ huv))]
    split_ifs
    · exact top_ne_bot
    · exact EReal.coe_ne_bot _
  rcases hv.2.eq_or_lt with e | v1
  · have : ends nu v = ⊤ := by
      rw [ends, ite_eq_right (by linarith : ¬v ≤ 0), ite_eq_left e.ge]
    rw [this, ends_in ⟨u0, huv.trans_le hv.2⟩]; exact EReal.coe_lt_top _
  · rw [ends_in ⟨u0, huv.trans v1⟩, ends_in ⟨u0.trans huv, v1⟩]
    exact EReal.coe_lt_coe_iff.mpr (score_mono h ⟨u0, huv.trans v1⟩ ⟨u0.trans huv, v1⟩ huv)

lemma ends_onto (h : 0 < nu) (p : EReal) : ∃ u ∈ Icc (0 : ℝ) 1, ends nu u = p := by
  induction p with
  | bot => exact ⟨0, by norm_num, by simp [ends]⟩
  | top => exact ⟨1, by norm_num, by simp [ends]⟩
  | coe z =>
    have m := below_mem h z
    refine ⟨below nu z, Ioo_subset_Icc_self m, ?_⟩
    rw [ends_in m]
    exact congrArg _ ((below_mono h).injective (score_spec h m))

/-! ## Rows of probabilities -/

/-- What is said of a series, in the scores of the Student law with `nu`. -/
noncomputable def toScore (nu : ℝ) : Side → Score
  | .seen u => .at (score nu u)
  | .range a b => .range (ends nu a) (ends nu b)

/-- A probability is in what is said of a series. -/
def Holds (p : ℝ) : Side → Prop
  | .seen u => u = p
  | .range a b => a ≤ p ∧ p ≤ b

/-- Ruled out by `u = v`. -/
def Ruled (s t : Side) : Prop := ∀ p ∈ Icc (0 : ℝ) 1, ¬(Holds p s ∧ Holds p t)

/-- Seen in both series at one probability. -/
def Tied : Side → Side → Prop
  | .seen u, .seen v => u = v
  | _, _ => False

/-- Seen in no series, not ruled out, and the ranges share one point only. -/
def Touch : Side → Side → Prop
  | .range a b, .range c d => max a c = min b d
  | _, _ => False

lemma toScore_legal (h : 0 < nu) {s : Side} (hs : s.Legal) : (toScore nu s).Legal := by
  cases s with
  | seen u => trivial
  | range a b => exact ends_mono h ⟨hs.1, hs.2.1.le.trans hs.2.2⟩ ⟨hs.1.trans hs.2.1.le, hs.2.2⟩ hs.2.1

lemma holds_iff (h : 0 < nu) {s : Side} (hs : s.Legal) {p : ℝ} (hp : p ∈ Icc (0 : ℝ) 1) :
    (toScore nu s).Holds (ends nu p) ↔ Holds p s := by
  have m := ends_mono h
  cases s with
  | seen u =>
    have hu : u ∈ Icc (0 : ℝ) 1 := ⟨hs.1.le, hs.2.le⟩
    simp only [toScore, Score.Holds, Holds]
    rw [← ends_in hs]; exact m.injOn.eq_iff hu hp
  | range a b =>
    exact and_congr (m.le_iff_le ⟨hs.1, hs.2.1.le.trans hs.2.2⟩ hp)
      (m.le_iff_le hp ⟨hs.1.trans hs.2.1.le, hs.2.2⟩)

lemma out_iff (h : 0 < nu) {s t : Side} (hs : s.Legal) (ht : t.Legal) :
    Out (toScore nu s) (toScore nu t) ↔ Ruled s t := by
  constructor
  · intro o p hp hh
    exact o (ends nu p) ⟨(holds_iff h hs hp).mpr hh.1, (holds_iff h ht hp).mpr hh.2⟩
  · intro o q hh
    obtain ⟨p, hp, rfl⟩ := ends_onto h q
    exact o p hp ⟨(holds_iff h hs hp).mp hh.1, (holds_iff h ht hp).mp hh.2⟩

/-- The least that the log of a row grows with, in `log (1 / √(1 - r²))`. -/
noncomputable def rate (nu : ℝ) (s t : Side) : ℝ :=
  open Classical in if Ruled s t then -(nu + 1) else if Tied s t then 1 else if Touch s t then -1 else 0

/-- Every row's log-likelihood is at least a constant and `rate` times the log of `1 / √(1 - r²)`. -/
lemma row_low (h : 0 < nu) {s t : Side} (hs : s.Legal) (ht : t.Legal) :
    ∃ c, ∀ r ∈ Ioo (1 / 2 : ℝ) 1, c + rate nu s t * -Real.log (e r)
      ≤ Real.log (like nu r (toScore nu s) (toScore nu t)) := by
  have hs' := toScore_legal h hs
  have ht' := toScore_legal h ht
  have fin : ∀ k : ℝ, (∃ g > 0, ∀ r ∈ Ioo (1 / 2 : ℝ) 1, g * e r ^ (-k)
      ≤ like nu r (toScore nu s) (toScore nu t)) → rate nu s t = k →
      ∃ c, ∀ r ∈ Ioo (1 / 2 : ℝ) 1, c + rate nu s t * -Real.log (e r)
        ≤ Real.log (like nu r (toScore nu s) (toScore nu t)) := by
    rintro k ⟨g, hg, low⟩ hk
    refine ⟨Real.log g, fun r hr => ?_⟩
    have e0 : 0 < e r := CopulasGauss.spread_pos ⟨by linarith [hr.1], hr.2⟩
    have pw := Real.rpow_pos_of_pos e0 (-k)
    have := Real.log_le_log (mul_pos hg pw) (low r hr)
    rw [Real.log_mul hg.ne' pw.ne', Real.log_rpow e0] at this
    rw [hk]; linarith
  by_cases o : Ruled s t
  · refine fin (-(nu + 1)) ?_ (by simp [rate, o])
    rw [neg_neg]; exact any_low h hs' ht'
  · have o' : ¬Out (toScore nu s) (toScore nu t) := fun x => o ((out_iff h hs ht).mp x)
    refine fin _ (goes_low h hs' ht' o') ?_
    simp only [Ruled, not_forall, not_not] at o
    obtain ⟨p, hp, h1, h2⟩ := o
    have o : ¬Ruled s t := fun x => x p hp ⟨h1, h2⟩
    cases s with
    | seen u => cases t with
      | seen v =>
        have : u = v := h1.trans h2.symm
        subst this
        simp [rate, o, Tied, toScore, power]
      | range c d => simp [rate, o, Tied, Touch, toScore, power]
    | range a b => cases t with
      | seen v => simp [rate, o, Tied, Touch, toScore, power]
      | range c d =>
        have ma : a ∈ Icc (0 : ℝ) 1 := ⟨hs.1, hs.2.1.le.trans hs.2.2⟩
        have mb : b ∈ Icc (0 : ℝ) 1 := ⟨hs.1.trans hs.2.1.le, hs.2.2⟩
        have mc : c ∈ Icc (0 : ℝ) 1 := ⟨ht.1, ht.2.1.le.trans ht.2.2⟩
        have md : d ∈ Icc (0 : ℝ) 1 := ⟨ht.1.trans ht.2.1.le, ht.2.2⟩
        have le : max a c ≤ min b d := max_le (le_min hs.2.1.le (h1.1.trans h2.2))
          (le_min (h2.1.trans h1.2) ht.2.1.le)
        have sh : Shares (ends nu a) (ends nu b) (ends nu c) (ends nu d) ↔ max a c < min b d := by
          have m := ends_mono h
          simp only [Shares, max_lt_iff, lt_min_iff]
          rw [m.lt_iff_lt ma mb, m.lt_iff_lt ma md, m.lt_iff_lt mc mb, m.lt_iff_lt mc md]
        by_cases tch : max a c = min b d
        · have : ¬Shares (ends nu a) (ends nu b) (ends nu c) (ends nu d) := by
            rw [sh, tch]; exact lt_irrefl _
          simp [rate, o, Tied, Touch, tch, toScore, power, this]
        · have : Shares (ends nu a) (ends nu b) (ends nu c) (ends nu d) :=
            sh.mpr (lt_of_le_of_ne le tch)
          simp [rate, o, Tied, Touch, tch, toScore, power, this]

/-- A row of probabilities: a window for each series (0 to 1 where there is none), and the count or
weight. -/
structure Row where
  one : Side
  two : Side
  window : (ℝ × ℝ) × (ℝ × ℝ)
  n : ℝ

def Row.Legal (q : Row) : Prop := q.one.Legal ∧ q.two.Legal ∧
  (Side.range q.window.1.1 q.window.1.2).Legal ∧ (Side.range q.window.2.1 q.window.2.2).Legal ∧ 0 < q.n

/-- The log-likelihood: the mass of a row's windows divides its likelihood. -/
noncomputable def logLik (rows : List Row) (nu r : ℝ) : ℝ :=
  (rows.map fun q => q.n * Real.log (like nu r (toScore nu q.one) (toScore nu q.two)
    / like nu r (toScore nu (.range q.window.1.1 q.window.1.2))
      (toScore nu (.range q.window.2.1 q.window.2.2)))).sum

/-- Row by row from below: the log-likelihood, with any windows, is at least a constant and the sum of
the rates times the log of `1 / √(1 - r²)`. -/
lemma rows_low (n0 : 0 < nu) {rows : List Row} (h : ∀ q ∈ rows, q.Legal) :
    ∃ c, ∀ r ∈ Ioo (1 / 2 : ℝ) 1, c + (rows.map fun q => q.n * rate nu q.one q.two).sum
      * -Real.log (e r) ≤ logLik rows nu r := by
  induction rows with
  | nil => exact ⟨0, fun r _ => by simp [logLik]⟩
  | cons q rows ih =>
    obtain ⟨c, hc⟩ := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
    obtain ⟨l1, l2, l3, l4, qn⟩ := h q List.mem_cons_self
    obtain ⟨k, hk⟩ := row_low n0 l1 l2
    refine ⟨q.n * k + c, fun r hr => ?_⟩
    have hr' : r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.1], hr.2⟩
    have e0 : 0 < e r := CopulasGauss.spread_pos hr'
    -- the mass of the windows is above 0 and at most 1
    have w1 : 0 < like nu r (toScore nu (.range q.window.1.1 q.window.1.2))
        (toScore nu (.range q.window.2.1 q.window.2.2)) := by
      obtain ⟨g, hg, low⟩ := any_low n0 (toScore_legal n0 l3) (toScore_legal n0 l4)
      exact (mul_pos hg (Real.rpow_pos_of_pos e0 _)).trans_le (low r hr)
    have w2 : like nu r (toScore nu (.range q.window.1.1 q.window.1.2))
        (toScore nu (.range q.window.2.1 q.window.2.2)) ≤ 1 := ranges_le_one n0 hr' _ _ _ _
    have p1 : 0 < like nu r (toScore nu q.one) (toScore nu q.two) := by
      obtain ⟨g, hg, low⟩ := any_low n0 (toScore_legal n0 l1) (toScore_legal n0 l2)
      exact (mul_pos hg (Real.rpow_pos_of_pos e0 _)).trans_le (low r hr)
    have up := Real.log_le_log p1 (le_div_self p1.le w1 w2)
    have a := mul_le_mul_of_nonneg_left ((hk r hr).trans up) qn.le
    have b := hc r hr
    simp only [logLik, List.map_cons, List.sum_cons] at b ⊢
    nlinarith

/-- The weight of the rows of which something holds. -/
noncomputable def weight (rows : List Row) (P : Side → Side → Prop) : ℝ :=
  open Classical in (rows.map fun q => if P q.one q.two then q.n else 0).sum

/-- **Theorem 9 (a)** of copulas.rst. The tied rows weigh more than the rows that are ruled out and
those seen in no series whose ranges share one point only: the log-likelihood has no bound, whatever
the windows. -/
theorem student_unbounded {rows : List Row} (h : ∀ q ∈ rows, q.Legal)
    (hT : weight rows Ruled + weight rows Touch < weight rows Tied) :
    ∃ nu > 0, Tendsto (fun r => logLik rows nu r) (𝓝[<] 1) atTop := by
  classical
  have F0 : 0 ≤ weight rows Ruled := List.sum_nonneg fun x hx => by
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    have := (h q hq).2.2.2.2.le
    split_ifs <;> linarith
  -- `F (nu + 1) + H < T` for a small `nu`
  set D := weight rows Tied - (weight rows Ruled + weight rows Touch) with hD
  have D0 : 0 < D := by rw [hD]; linarith
  set nu := D / (2 * (weight rows Ruled + 1)) with hnu
  have n0 : 0 < nu := by positivity
  have small : weight rows Ruled * nu < D := by
    rw [hnu, mul_div_assoc', div_lt_iff₀ (by positivity)]; nlinarith
  refine ⟨nu, n0, ?_⟩
  -- the sum of the rates is above 0
  have rates : (rows.map fun q => q.n * rate nu q.one q.two).sum
      ≥ weight rows Tied - weight rows Touch - (nu + 1) * weight rows Ruled := by
    clear hT F0 small n0 hnu D0 hD
    generalize nu = m
    induction rows with
    | nil => simp [weight]
    | cons q rows ih =>
      have := ih fun x hx => h x (List.mem_cons_of_mem _ hx)
      obtain ⟨l1, l2, -, -, qn⟩ := h q List.mem_cons_self
      -- a row is not two of these at once
      have x1 : Tied q.one q.two → ¬Ruled q.one q.two := by
        intro t o
        rcases hq1 : q.one with u | ⟨a, b⟩ <;> rcases hq2 : q.two with v | ⟨c, d⟩ <;>
          rw [hq1, hq2] at t o
        · rw [hq1] at l1
          exact o u ⟨l1.1.le, l1.2.le⟩ ⟨rfl, Eq.symm t⟩
        all_goals exact t.elim
      have x2 : Tied q.one q.two → ¬Touch q.one q.two := by
        intro t o
        rcases hq1 : q.one with u | ⟨a, b⟩ <;> rcases hq2 : q.two with v | ⟨c, d⟩ <;>
          rw [hq1, hq2] at t o
        · exact o.elim
        all_goals exact t.elim
      have x3 : Touch q.one q.two → ¬Ruled q.one q.two := by
        intro t o
        rcases hq1 : q.one with u | ⟨a, b⟩ <;> rcases hq2 : q.two with v | ⟨c, d⟩ <;>
          rw [hq1, hq2] at t o
        · exact t.elim
        · exact t.elim
        · exact t.elim
        · rw [hq1] at l1; rw [hq2] at l2
          have t : max a c = min b d := t
          refine o (max a c) ⟨l1.1.trans (le_max_left _ _), ?_⟩ ⟨⟨le_max_left _ _, ?_⟩,
            ⟨le_max_right _ _, ?_⟩⟩
          · exact max_le (l1.2.1.le.trans l1.2.2) (l2.2.1.le.trans l2.2.2)
          · rw [t]; exact min_le_left _ _
          · rw [t]; exact min_le_right _ _
      simp only [weight, List.map_cons, List.sum_cons] at this ⊢
      have one : q.n * rate m q.one q.two = (if Tied q.one q.two then q.n else 0)
          - (if Touch q.one q.two then q.n else 0)
          - (m + 1) * (if Ruled q.one q.two then q.n else 0) := by
        simp only [rate]
        by_cases a : Tied q.one q.two
        · simp [a, x1 a, x2 a]
        · by_cases b : Touch q.one q.two
          · simp [a, b, x3 b]
          · by_cases c : Ruled q.one q.two <;> simp [a, b, c]; ring
      rw [one]; linarith
  have pos : 0 < (rows.map fun q => q.n * rate nu q.one q.two).sum := by nlinarith
  obtain ⟨c, hc⟩ := rows_low n0 h
  refine tendsto_atTop_mono' _ ?_ (tendsto_atTop_add_const_left _ c
    ((Real.tendsto_log_atTop.comp CopulasGauss.far_top).const_mul_atTop pos))
  filter_upwards [near_one] with r hr
  have := hc r hr
  simp only [Function.comp, CopulasGauss.far, Real.log_inv]
  exact this

/-- **Theorem 9 (a)** of copulas.rst: then there is no best answer, over all `nu > 0` and
`-1 < r < 1`. -/
theorem student_none {rows : List Row} (h : ∀ q ∈ rows, q.Legal)
    (hT : weight rows Ruled + weight rows Touch < weight rows Tied) :
    ¬∃ nu > 0, ∃ r ∈ Ioo (-1 : ℝ) 1, ∀ m > 0, ∀ s ∈ Ioo (-1 : ℝ) 1,
      logLik rows m s ≤ logLik rows nu r := by
  rintro ⟨nu, -, r, -, hmax⟩
  obtain ⟨m, hm, up⟩ := student_unbounded h hT
  obtain ⟨s, h1, h2⟩ := ((up.eventually_gt_atTop (logLik rows nu r)).and near_one).exists
  exact absurd (hmax m hm s ⟨by linarith [h2.1], h2.2⟩) (not_le.mpr h1)

/-! ## The opposite rows -/

lemma dens_neg (nu z : ℝ) : dens nu (-z) = dens nu z := by simp [dens, curve]

lemma score_turn (h : 0 < nu) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : score nu (1 - u) = -score nu u := by
  have hu' : 1 - u ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hu.2], by linarith [hu.1]⟩
  refine (below_mono h).injective ?_
  rw [score_spec h hu']
  have h1 : below nu (-score nu u) = ∫ y in Ioi (score nu u), dens nu y := by
    have := integral_comp_neg_Iic (-score nu u) (dens nu)
    simp only [dens_neg, neg_neg] at this
    exact this
  have h2 := intervalIntegral.integral_Iic_add_Ioi (μ := volume) (b := score nu u) (f := dens nu)
    (dens_integrable h).integrableOn (dens_integrable h).integrableOn
  rw [dens_whole h] at h2
  have h3 : ∫ y in Iic (score nu u), dens nu y = u := score_spec h hu
  rw [h1]; linarith

lemma ends_turn (h : 0 < nu) (u : ℝ) : ends nu (1 - u) = -ends nu u := by
  by_cases h0 : u ≤ 0
  · have : ends nu u = ⊥ := ite_eq_left h0
    rw [this, ends, ite_eq_right (by linarith), ite_eq_left (by linarith)]; rfl
  by_cases h1 : 1 ≤ u
  · have : ends nu u = ⊤ := by rw [ends, ite_eq_right h0, ite_eq_left h1]
    rw [this, ends, ite_eq_left (by linarith)]; rfl
  · have hu : u ∈ Ioo (0 : ℝ) 1 := ⟨not_le.mp h0, not_le.mp h1⟩
    rw [ends_in hu, ends_in ⟨by linarith [hu.2], by linarith [hu.1]⟩, score_turn h hu]; rfl

/-- What is said of a series, read from its other end. -/
def turn : Side → Side
  | .seen u => .seen (1 - u)
  | .range a b => .range (1 - b) (1 - a)

lemma turn_score (h : 0 < nu) {s : Side} (hs : s.Legal) :
    toScore nu (turn s) = (toScore nu s).turn := by
  cases s with
  | seen u => simp only [turn, toScore, Score.turn]; rw [score_turn h hs]
  | range a b => simp only [turn, toScore, Score.turn]; rw [ends_turn h, ends_turn h]

lemma next_turn (nu r x y : ℝ) : next nu (-r) x y = next nu r x (-y) := by
  have : (-y - r * x) / scale nu r x = -((y - -r * x) / scale nu r x) := by ring
  simp only [next, scale, neg_sq] at this ⊢
  rw [this, dens_neg]

lemma chance_turn (nu r x : ℝ) (c d : EReal) : chance nu (-r) x c d = chance nu r x (-d) (-c) := by
  have := integral_neg_eq_self (μ := volume) fun y => inside (-d) (-c) y * next nu r x y
  rw [chance, chance, ← this]
  congr 1; funext y
  rw [next_turn]
  congr 1
  have i1 : (-d < ((-y : ℝ) : EReal)) ↔ (y : EReal) < d := by
    rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff
  have i2 : (((-y : ℝ) : EReal) < -c) ↔ c < (y : EReal) := by
    rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff
  simp only [inside, i1, i2, and_comm]

/-- The Student-t with `-r` is that with `r`, the second series turned. -/
theorem student_turn (nu r : ℝ) (s t : Score) : like nu (-r) s t = like nu r s t.turn := by
  cases s with
  | «at» a => cases t with
    | «at» b => simp only [like, Score.turn]; rw [next_turn, dens_neg]
    | range c d => exact chance_turn nu r a c d
  | range a b => cases t with
    | «at» c =>
      simp only [like, Score.turn, chance, next, scale, neg_sq]
      congr 1; funext y; ring_nf
    | range c d => simp only [like, Score.turn, chance_turn]

/-- A row with its second series turned. -/
def Row.turn (q : Row) : Row :=
  ⟨q.one, CopulasStudent.turn q.two, (q.window.1, (1 - q.window.2.2, 1 - q.window.2.1)), q.n⟩

lemma turn_legal {s : Side} (h : s.Legal) : (turn s).Legal := by
  cases s with
  | seen u => exact ⟨by linarith [h.2], by linarith [h.1]⟩
  | range a b => exact ⟨by linarith [h.2.2], by linarith [h.2.1], by linarith [h.1]⟩

/-- **Theorem 9 (a)** of copulas.rst for the opposite rows, `u + v = 1`: the same, one series
turned. -/
theorem student_none_opposite {rows : List Row} (h : ∀ q ∈ rows, q.Legal)
    (hT : weight (rows.map Row.turn) Ruled + weight (rows.map Row.turn) Touch
      < weight (rows.map Row.turn) Tied) :
    ¬∃ nu > 0, ∃ r ∈ Ioo (-1 : ℝ) 1, ∀ m > 0, ∀ s ∈ Ioo (-1 : ℝ) 1,
      logLik rows m s ≤ logLik rows nu r := by
  have h' : ∀ q ∈ rows.map Row.turn, q.Legal := by
    intro x hx
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
    obtain ⟨l1, l2, l3, l4, l5⟩ := h q hq
    exact ⟨l1, turn_legal l2, l3, turn_legal l4, l5⟩
  have eq : ∀ m > 0, ∀ s, logLik rows m (-s) = logLik (rows.map Row.turn) m s := by
    intro m hm s
    simp only [logLik, List.map_map]
    congr 1
    refine List.map_congr_left fun q hq => ?_
    obtain ⟨l1, l2, l3, l4, l5⟩ := h q hq
    have t1 := turn_score hm l2
    have t2 := turn_score hm l4
    simp only [turn] at t2
    simp only [Function.comp, Row.turn]
    rw [student_turn, student_turn, t1, t2]
  have neg : ∀ s ∈ Ioo (-1 : ℝ) 1, -s ∈ Ioo (-1 : ℝ) 1 := fun s hs =>
    ⟨by linarith [hs.2], by linarith [hs.1]⟩
  rintro ⟨nu, hn, r, hr, hmax⟩
  refine student_none h' hT ⟨nu, hn, -r, neg r hr, fun m hm s hs => ?_⟩
  rw [← eq m hm, ← eq nu hn, neg_neg]
  exact hmax m hm (-s) (neg s hs)

end Surpyval.CopulasStudent

#print axioms Surpyval.CopulasStudent.student_unbounded
#print axioms Surpyval.CopulasStudent.student_none
#print axioms Surpyval.CopulasStudent.student_none_opposite
