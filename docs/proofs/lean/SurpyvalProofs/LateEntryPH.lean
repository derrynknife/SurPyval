import SurpyvalProofs.ExistencePH

/-!
# When a Weibull regression with late entry has a best answer

`WeibullPH` on failures at known ages and units still running, each under watch from an age of its own, with any number of
covariates of full rank. That there is one peak at most is in `OnePeakPH.lean`. There is a best answer exactly if no rule explains
every row (`RuleExplains`), the covariates do not separate the rows (`NotSeparated`), and,

* if some unit was watched from the age `0` on, nothing more (`ph_best_iff_from_start`);
* if every unit came late, the likelihood rises from the *edge* (`ph_best_iff_late`).

The edge is where the shape goes to 0 and the hazard stays: there it is constant in the log of the age, and depends on the covariates
alone. `edgeLik` is the log-likelihood of such a law, the limit of that of the regressions (`edge_is_limit`), and `edgeSlope` the slope
with which it starts to change as the shape leaves 0 (`edgeSlope_is_slope`). The likelihood rises from the edge if that slope is above 0 at the best
law there. This is Theorem 11 of `docs/proofs/truncated_regressions.rst` for its data of the kind (a), with a unit watched from the
start as well.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-! ## The edge -/

/-- The log-likelihood of the laws with a hazard constant in the log of the age, `exp (c + kappa ⬝ᵥ z)` for a unit
with the covariates `z`. -/
noncomputable def edgeLik (rows : List (PHRow p)) (c : ℝ) (kappa : Fin p → ℝ) : ℝ :=
  (rows.map fun r => r.row.failed * (c + kappa ⬝ᵥ r.z - log r.row.last) -
    r.row.n * (exp (c + kappa ⬝ᵥ r.z) * (log r.row.last - log r.row.l))).sum

/-- The slope with which the log-likelihood changes as the shape leaves 0. -/
noncomputable def edgeSlope (rows : List (PHRow p)) (c : ℝ) (kappa : Fin p → ℝ) : ℝ :=
  (rows.map fun r => r.row.failed * log r.row.last -
    r.row.n * (exp (c + kappa ⬝ᵥ r.z) * ((log r.row.last ^ 2 - log r.row.l ^ 2) / 2))).sum

/-- The best law of the edge. -/
def IsEdgeBest (rows : List (PHRow p)) (c : ℝ) (kappa : Fin p → ℝ) : Prop :=
  ∀ c' kappa', edgeLik rows c' kappa' ≤ edgeLik rows c kappa

/-- From the best law of the edge the log-likelihood rises. -/
def RisesFromEdge (rows : List (PHRow p)) : Prop :=
  ∃ c kappa, IsEdgeBest rows c kappa ∧ 0 < edgeSlope rows c kappa

/-! ## The log-likelihood in the chart -/

/-- what a row adds, for the cumulative hazard `h` while it was watched -/
noncomputable def rowAt (r : PHRow p) (e : ℝ × ℝ × (Fin p → ℝ)) (h : ℝ) : ℝ :=
  r.row.failed * (place r e + e.1 * log r.row.last - log r.row.last) - r.row.n * h

/-- the log-likelihood at the shape `e.1` -/
noncomputable def lik (rows : List (PHRow p)) (e : ℝ × ℝ × (Fin p → ℝ)) : ℝ :=
  (rows.map fun r => rowAt r e (exp (place r e) * r.row.watch e.1)).sum

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hf : ∀ r ∈ rows, r.row.Followed)
include h hf

lemma phLogLik_eq_lik {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1) :
    phLogLik rows (scaleOf (e.1, e.2.1)) e.1 e.2.2 = lik rows e := by
  unfold phLogLik lik
  refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
  rw [phScale_followed he, row_followed (h r hr) (hf r hr) (p := (e.1, e.2.1 + e.2.2 ⬝ᵥ r.z)) he]
  rfl

lemma phLogLik_eq_lik' {a b : ℝ} (g : Fin p → ℝ) (ha : 0 < a) (hb : 0 < b) :
    phLogLik rows a b g = lik rows (b, log (b * a ^ (-b)), g) := by
  rw [← phLogLik_eq_lik h hf (e := (b, log (b * a ^ (-b)), g)) hb]
  simp only
  rw [scaleOf_chart a b ha hb]

lemma phBest_of_lik {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1)
    (hmax : ∀ e' : ℝ × ℝ × (Fin p → ℝ), 0 < e'.1 → lik rows e' ≤ lik rows e) :
    IsPHBest rows (scaleOf (e.1, e.2.1)) e.1 e.2.2 := by
  refine ⟨scaleOf_pos he, he, fun a b g ha hb => ?_⟩
  rw [phLogLik_eq_lik h hf he, phLogLik_eq_lik' h hf g ha hb]
  exact hmax (b, log (b * a ^ (-b)), g) hb

lemma lik_of_phBest {a b : ℝ} {g : Fin p → ℝ} (hbest : IsPHBest rows a b g)
    {e : ℝ × ℝ × (Fin p → ℝ)} (he : 0 < e.1) : lik rows e ≤ lik rows (b, log (b * a ^ (-b)), g) := by
  rw [← phLogLik_eq_lik h hf he, ← phLogLik_eq_lik' h hf g hbest.1 hbest.2.1]
  exact hbest.2.2 _ _ _ (scaleOf_pos (p := (e.1, e.2.1)) he) he

/-! ## If a rule explains every row, or some mix is one-sided -/

lemma unsaid {r : PHRow p} (hr : r ∈ rows) (hs : ¬r.row.Says) :
    r.row.l = r.row.last ∧ r.row.failed = 0 := by
  obtain ⟨-, -, hlx, hs', h0, h1⟩ := Row.ages (h r hr) (hf r hr)
  exact ⟨le_antisymm hlx (not_lt.mp fun h' => hs (hs'.mpr h')),
    le_antisymm (not_lt.mp fun h' => hs (h1 h')) h0⟩

lemma none_if_rule_followed (hs : ∃ r ∈ rows, r.row.Says) (hr : RuleExplains rows) :
    ¬∃ a b g, IsPHBest rows a b g := by
  rintro ⟨a, b, g, hbest⟩
  obtain ⟨c, kappa, hr⟩ := hr
  have hb := hbest.2.1
  set c1 := log (b * a ^ (-b))
  have k := lik_of_phBest h hf hbest (e := (b + 1, c1 - c, g - kappa)) (show 0 < b + 1 by linarith)
  refine absurd k (not_le.mpr ?_)
  have gain : ∀ r ∈ rows, r.row.Says →
      rowAt r (b, c1, g) (exp (place r (b, c1, g)) * r.row.watch b) <
        rowAt r (b + 1, c1 - c, g - kappa)
          (exp (place r (b + 1, c1 - c, g - kappa)) * r.row.watch (b + 1)) := by
    intro r hrow hs
    obtain ⟨hn, hl, -, hs', -⟩ := Row.ages (h r hrow) (hf r hrow)
    have he := hr r hrow
    set q := c + kappa ⬝ᵥ r.z with hq
    have move : place r (b + 1, c1 - c, g - kappa) = place r (b, c1, g) - q := by
      simp only [place, sub_dotProduct, hq]; ring
    -- the unit was not watched beyond the rule's age, and a failure is at it
    have hx : r.row.last ≤ exp q ∧ r.row.failed * log r.row.last = r.row.failed * q := by
      obtain ⟨htop, x, hx | hx⟩ := hf r hrow
      · simp only [Row.ExplainedBy, hx, htop] at he
        have : x = exp q := le_antisymm he.1 (he.2 (WithTop.coe_lt_top x))
        simp [Row.last, hx, this]
      · simp only [Row.ExplainedBy, hx] at he
        simp only [Row.Says, hx] at hs
        simpa [Row.last, Row.failed, hx] using he hs
    have k := watch_gather hl (hs'.mp hs) hx.1 hb (lt_add_one b)
    rw [log_exp] at k
    have k2 : exp (place r (b, c1, g) - q) * r.row.watch (b + 1) <
        exp (place r (b, c1, g)) * r.row.watch b := by
      have e1 : exp (place r (b, c1, g) - q) =
          exp (place r (b, c1, g) + b * q) * exp (-((b + 1) * q)) := by
        rw [← exp_add]; ring_nf
      have e2 : exp (place r (b, c1, g)) = exp (place r (b, c1, g) + b * q) * exp (-(b * q)) := by
        rw [← exp_add]; ring_nf
      rw [e1, e2]
      nlinarith [mul_lt_mul_of_pos_left k (exp_pos (place r (b, c1, g) + b * q))]
    unfold rowAt
    simp only
    rw [move]
    have e3 : r.row.failed * (place r (b, c1, g) - q + (b + 1) * log r.row.last - log r.row.last) =
        r.row.failed * (place r (b, c1, g) + b * log r.row.last - log r.row.last) := by
      linear_combination hx.2
    rw [e3]
    linarith [mul_lt_mul_of_pos_left k2 hn]
  obtain ⟨r, hrow, hs⟩ := hs
  unfold lik
  refine List.sum_lt_sum _ _ (fun r hrow => ?_) ⟨r, hrow, gain r hrow hs⟩
  by_cases hs : r.row.Says
  · exact (gain r hrow hs).le
  · obtain ⟨e1, e2⟩ := unsaid h hf hrow hs
    simp [rowAt, Row.watch, e1, e2]

lemma none_if_oneSided_followed (ho : OneSided rows) : ¬∃ a b g, IsPHBest rows a b g := by
  rintro ⟨a, b, g, hbest⟩
  obtain ⟨c, kappa, h1, h2, r, hrow, hs, hne⟩ := ho
  have hb := hbest.2.1
  set c1 := log (b * a ^ (-b))
  have k := lik_of_phBest h hf hbest (e := (b, c1 + c, g + kappa)) hb
  refine absurd k (not_le.mpr ?_)
  have move : ∀ r : PHRow p, place r (b, c1 + c, g + kappa) =
      place r (b, c1, g) + (c + kappa ⬝ᵥ r.z) := fun r => by
    simp only [place, add_dotProduct]; ring
  -- failures stay, and running units lose hazard
  have sides : ∀ r ∈ rows, r.row.Says → c + kappa ⬝ᵥ r.z ≤ 0 ∧
      r.row.failed * (c + kappa ⬝ᵥ r.z) = 0 := by
    intro r hrow hs
    obtain ⟨htop, x, hx | hx⟩ := hf r hrow
    · have hl := (h r hrow).2.2
      simp only [hx] at hl
      have k1 := h1 r hrow (by simpa [Row.StartsInside, hx] using hl.1)
      have k2 := h2 r hrow (by simp [Row.EndsInside, hx, htop])
      have : c + kappa ⬝ᵥ r.z = 0 := le_antisymm k1 k2
      exact ⟨k1, by rw [this, mul_zero]⟩
    · refine ⟨h1 r hrow ?_, by simp [Row.failed, hx]⟩
      simpa [Row.StartsInside, Row.Says, hx] using hs
  have gain : ∀ r ∈ rows, r.row.Says →
      rowAt r (b, c1, g) (exp (place r (b, c1, g)) * r.row.watch b) ≤
        rowAt r (b, c1 + c, g + kappa) (exp (place r (b, c1 + c, g + kappa)) * r.row.watch b) ∧
      (c + kappa ⬝ᵥ r.z ≠ 0 → rowAt r (b, c1, g) (exp (place r (b, c1, g)) * r.row.watch b) <
        rowAt r (b, c1 + c, g + kappa) (exp (place r (b, c1 + c, g + kappa)) * r.row.watch b)) := by
    intro r hrow hs
    obtain ⟨hn, hl, -, hs', -⟩ := Row.ages (h r hrow) (hf r hrow)
    obtain ⟨k1, k2⟩ := sides r hrow hs
    have hw := watch_pos hl (hs'.mp hs) hb
    unfold rowAt
    simp only
    rw [move]
    generalize c + kappa ⬝ᵥ r.z = q at k1 k2 ⊢
    generalize place r (b, c1, g) = w
    have hnw := mul_pos hn hw
    refine ⟨?_, fun hq => ?_⟩
    · have := exp_le_exp.mpr (show w + q ≤ w by linarith)
      nlinarith [mul_le_mul_of_nonneg_right this hnw.le]
    · have := exp_lt_exp.mpr (show w + q < w by linarith [lt_of_le_of_ne k1 hq])
      nlinarith [mul_lt_mul_of_pos_right this hnw]
  unfold lik
  refine List.sum_lt_sum _ _ (fun r hrow => ?_) ⟨r, hrow, (gain r hrow hs).2 hne⟩
  by_cases hs : r.row.Says
  · exact (gain r hrow hs).1
  · obtain ⟨e1, e2⟩ := unsaid h hf hrow hs
    simp [rowAt, Row.watch, e1, e2]

end

/-! ## If neither: the points above any level are bounded -/

/-- how far a row is from being explained, along the direction `(b, w)` -/
noncomputable def offF (row : Row) (b w : ℝ) : ℝ :=
  (if row.l < row.last then max (b * log row.last + w) 0 else 0) +
    if 0 < row.failed then max (-(b * log row.last + w)) 0 else 0

lemma offF_nonneg (row : Row) (b w : ℝ) : 0 ≤ offF row b w := by
  have h1 : ∀ y : ℝ, 0 ≤ max y 0 := fun y => le_max_right _ _
  unfold offF
  refine add_nonneg ?_ ?_
  · split_ifs
    · exact h1 _
    · exact le_rfl
  · split_ifs
    · exact h1 _
    · exact le_rfl

lemma offF_scale (row : Row) (b w : ℝ) {t : ℝ} (ht : 0 ≤ t) :
    offF row (t * b) (t * w) = t * offF row b w := by
  have k : ∀ y : ℝ, max (t * y) 0 = t * max y 0 := fun y => by
    rw [mul_max_of_nonneg _ _ ht, mul_zero]
  have e : t * b * log row.last + t * w = t * (b * log row.last + w) := by ring
  have e' : -(t * (b * log row.last + w)) = t * -(b * log row.last + w) := by ring
  unfold offF
  rw [e, e', k, k]
  split_ifs <;> ring

lemma offF_continuous (row : Row) : Continuous fun q : ℝ × ℝ => offF row q.1 q.2 := by
  unfold offF
  split_ifs <;> fun_prop

/-- a part of the time watched, on the log of the age, that is above 0 and at most 1 -/
noncomputable def reach (row : Row) : ℝ :=
  if row.l = 0 then 1 else min 1 (log row.last - log row.l)

lemma reach_pos {row : Row} (hl : 0 ≤ row.l) (h : row.l < row.last) : 0 < reach row ∧ reach row ≤ 1 := by
  unfold reach
  split_ifs with h0
  · exact ⟨one_pos, le_rfl⟩
  · exact ⟨lt_min one_pos (sub_pos.mpr (log_lt_log (lt_of_le_of_ne hl (Ne.symm h0)) h)), min_le_left _ _⟩

/-- the hazard met is at least that of a last part of the time watched -/
lemma watch_ge {row : Row} (hl : 0 ≤ row.l) (h : row.l < row.last) {b : ℝ} (hb : 0 < b) :
    reach row * exp (b * log row.last) / (1 + b) ≤ row.watch b := by
  have hx : 0 < row.last := lt_of_le_of_lt hl h
  have hE := exp_pos (b * log row.last)
  unfold reach Row.watch
  split_ifs with h0
  · rw [h0, zero_rpow hb.ne', sub_zero, rpow_def_of_pos hx, mul_comm (log row.last) b, one_mul]
    exact div_le_div_of_nonneg_left hE.le hb (by linarith)
  · have hl' : 0 < row.l := lt_of_le_of_ne hl (Ne.symm h0)
    set d := log row.last - log row.l with hd
    have hd0 : 0 < d := sub_pos.mpr (log_lt_log hl' h)
    have e1 : row.l ^ b = exp (b * log row.last) * exp (-(b * d)) := by
      rw [rpow_def_of_pos hl', ← exp_add, hd]; ring_nf
    rw [e1, rpow_def_of_pos hx, mul_comm (log row.last) b, div_le_div_iff₀ (by linarith) hb]
    have hbd : 0 < b * d := mul_pos hb hd0
    have k1 : exp (-(b * d)) * (1 + b * d) ≤ 1 := by
      have h1 : exp (-(b * d)) * exp (b * d) = 1 := by rw [← exp_add]; simp
      have h2 := mul_le_mul_of_nonneg_left (add_one_le_exp (b * d)) (exp_pos (-(b * d))).le
      linarith
    have m1 : min 1 d ≤ 1 := min_le_left _ _
    have m2 : min 1 d ≤ d := min_le_right _ _
    have m0 : 0 < min 1 d := lt_min one_pos hd0
    -- `u / (1 + u) ≤ 1 - exp (-u)`
    have k2 : min 1 d * b * (1 + b * d) ≤ b * d * (1 + b) := by
      nlinarith [mul_nonneg hb.le (sub_nonneg.mpr m2), mul_nonneg (mul_pos hb hbd).le (sub_nonneg.mpr m1)]
    have k3 : b * d ≤ (1 - exp (-(b * d))) * (1 + b * d) := by nlinarith
    have k4 : min 1 d * b ≤ (1 - exp (-(b * d))) * (1 + b) := by
      have h1 : min 1 d * b * (1 + b * d) ≤ (1 - exp (-(b * d))) * (1 + b) * (1 + b * d) := by
        nlinarith [mul_le_mul_of_nonneg_right k3 (by linarith : (0:ℝ) ≤ 1 + b)]
      exact le_of_mul_le_mul_right h1 (by linarith)
    nlinarith [mul_le_mul_of_nonneg_left k4 hE.le]

/-- the part of the bound that does not depend on the point -/
noncomputable def spare (row : Row) : ℝ :=
  2 * row.n * (log 2 - log (reach row)) + row.n * |log row.last|

/-- A row falls at least as fast as a line in every direction that does not explain it, but for a log of the shape. -/
lemma rowAt_le {r : PHRow p} (h : r.row.Legal) (hf : r.row.Followed) {e : ℝ × ℝ × (Fin p → ℝ)}
    (hb : 0 ≤ e.1) {H : ℝ} (hH : 0 ≤ H)
    (hH' : r.row.l < r.row.last → reach r.row * exp (place r e + e.1 * log r.row.last) / (1 + e.1) ≤ H) :
    rowAt r e H ≤ |spare r.row| + 2 * r.row.n * log (1 + e.1) - r.row.n * offF r.row e.1 (place r e) := by
  obtain ⟨hn, hl, hlx, hs', hf0, hf1⟩ := Row.ages h hf
  have hfn : r.row.failed = 0 ∨ r.row.failed = r.row.n := by
    unfold Row.failed; split
    · exact Or.inr rfl
    · exact Or.inl rfl
  have hlog : 0 ≤ log (1 + e.1) := log_nonneg (by linarith)
  have hsp := le_abs_self (spare r.row)
  unfold rowAt offF
  set n := r.row.n
  set y := log r.row.last
  have ez : place r e + e.1 * y - y = (e.1 * y + place r e) - y := by ring
  rw [ez]
  rw [add_comm (place r e) (e.1 * y)] at hH'
  generalize e.1 * y + place r e = z at hH' ⊢
  by_cases hlt : r.row.l < r.row.last
  · obtain ⟨hA0, hA1⟩ := reach_pos hl hlt
    have hq : 0 < n * reach r.row / (1 + e.1) := by positivity
    have k := linear_exp_le (show 0 < 2 * n by linarith) hq z
    have e1 : log (2 * n / (n * reach r.row / (1 + e.1))) =
        log 2 + log (1 + e.1) - log (reach r.row) := by
      rw [show 2 * n / (n * reach r.row / (1 + e.1)) = 2 * (1 + e.1) / reach r.row by field_simp,
        log_div (by positivity) hA0.ne', log_mul two_ne_zero (by linarith)]
    rw [e1] at k
    have k2 : n * reach r.row / (1 + e.1) * exp z ≤ n * H := by
      have := mul_le_mul_of_nonneg_left (hH' hlt) hn.le
      calc _ = n * (reach r.row * exp z / (1 + e.1)) := by ring
        _ ≤ _ := this
    have hs2 : spare r.row = 2 * n * (log 2 - log (reach r.row)) + n * |y| := rfl
    have hr0 : 0 ≤ log 2 - log (reach r.row) := by
      linarith [log_nonpos hA0.le hA1, log_pos one_lt_two]
    have hr1 := mul_nonneg (show 0 ≤ 2 * n by linarith) hr0
    have hr2 := mul_nonneg (show 0 ≤ 2 * n by linarith) hlog
    have ya := neg_abs_le y
    have yb := mul_le_mul_of_nonneg_left (show -y ≤ |y| by linarith) hn.le
    have yc := mul_nonneg hn.le (abs_nonneg y)
    have q0 : 0 < n * reach r.row / (1 + e.1) * exp z := mul_pos hq (exp_pos z)
    rw [ite_eq_left hlt]
    rcases le_total z 0 with hz | hz
    · rw [max_eq_right hz, max_eq_left (by linarith : (0:ℝ) ≤ -z)]
      rcases hfn with hf' | hf'
      · rw [hf', ite_eq_right (lt_irrefl _)]; linarith
      · rw [hf', ite_eq_left hn]; nlinarith
    · rw [max_eq_left hz, max_eq_right (by linarith : -z ≤ 0)]
      have nz := mul_nonneg hn.le hz
      rcases hfn with hf' | hf'
      · rw [hf', ite_eq_right (lt_irrefl _)]; nlinarith
      · rw [hf', ite_eq_left hn]; nlinarith
  · have h0 : r.row.failed = 0 := by
      refine le_antisymm (not_lt.mp fun h' => hlt (hs'.mp (hf1 h'))) hf0
    rw [ite_eq_right hlt, h0, ite_eq_right (lt_irrefl _)]
    nlinarith [mul_nonneg hn.le hH, mul_nonneg hn.le hlog, abs_nonneg (spare r.row)]

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hf : ∀ r ∈ rows, r.row.Followed)
include h hf

section
variable (hk : FullRank rows) (hr : ¬RuleExplains rows) (ho : ¬OneSided rows)
include hk hr ho

/-- Every direction leaves some row unexplained. -/
lemma direction_offF {e : ℝ × ℝ × (Fin p → ℝ)} (hb : 0 ≤ e.1)
    (h0 : ∀ r ∈ rows, offF r.row e.1 (place r e) = 0) : e = 0 := by
  have m1 : ∀ y : ℝ, 0 ≤ max y 0 := fun y => le_max_right _ _
  have m2 : ∀ y : ℝ, max y 0 = 0 → y ≤ 0 := fun y hy => hy ▸ le_max_left y 0
  have k : ∀ r ∈ rows, (r.row.l < r.row.last → e.1 * log r.row.last + place r e ≤ 0) ∧
      (0 < r.row.failed → 0 ≤ e.1 * log r.row.last + place r e) := by
    intro r hrow
    have h1 := h0 r hrow
    unfold offF at h1
    constructor
    · intro hlt
      rw [ite_eq_left hlt] at h1
      refine m2 _ (le_antisymm ?_ (m1 _))
      have : 0 ≤ if 0 < r.row.failed then max (-(e.1 * log r.row.last + place r e)) 0 else 0 := by
        split_ifs
        · exact m1 _
        · exact le_rfl
      linarith
    · intro hf0
      rw [ite_eq_left hf0] at h1
      have : 0 ≤ if r.row.l < r.row.last then max (e.1 * log r.row.last + place r e) 0 else 0 := by
        split_ifs
        · exact m1 _
        · exact le_rfl
      have := m2 _ (le_antisymm (by linarith) (m1 (-(e.1 * log r.row.last + place r e))))
      linarith
  have start : ∀ r ∈ rows, r.row.Says ↔ r.row.l < r.row.last := fun r hrow =>
    (Row.ages (h r hrow) (hf r hrow)).2.2.2.1
  rcases hb.eq_or_lt with hb | hb
  · rw [← hb] at k
    simp only [zero_mul, zero_add] at k
    have all : ∀ r ∈ rows, r.row.Says → e.2.1 + e.2.2 ⬝ᵥ r.z = 0 := by
      intro r hrow hs
      by_contra hne
      refine ho ⟨e.2.1, e.2.2, fun r hrow hs => ?_, fun r hrow hs => ?_, r, hrow, hs, hne⟩
      · refine (k r hrow).1 ((start r hrow).mp ?_)
        obtain ⟨-, x, hx | hx⟩ := hf r hrow
        · simp [Row.Says, hx]
        · simpa [Row.StartsInside, Row.Says, hx] using hs
      · refine (k r hrow).2 ?_
        obtain ⟨-, x, hx | hx⟩ := hf r hrow
        · simpa [Row.failed, hx] using (h r hrow).1
        · simp [Row.EndsInside, hx] at hs
    have := hk _ _ all
    exact Prod.ext hb.symm (Prod.ext this.1 this.2)
  · exfalso
    apply hr
    refine ⟨-e.2.1 / e.1, (-1 / e.1) • e.2.2, fun r hrow => ?_⟩
    have ht : -e.2.1 / e.1 + ((-1 / e.1) • e.2.2) ⬝ᵥ r.z = -place r e / e.1 := by
      rw [smul_dotProduct, smul_eq_mul, place]; ring
    rw [ht]
    obtain ⟨hn, hl, -⟩ := Row.ages (h r hrow) (hf r hrow)
    obtain ⟨k1, k2⟩ := k r hrow
    have le_t : r.row.l < r.row.last → r.row.last ≤ exp (-place r e / e.1) := fun hlt => by
      rw [← log_le_iff_le_exp (lt_of_le_of_lt hl hlt), le_div_iff₀ hb]; linarith [k1 hlt]
    obtain ⟨-, x, hx | hx⟩ := hf r hrow
    · have hlt : r.row.l < r.row.last := (start r hrow).mp (by simp [Row.Says, hx])
      have h1 := le_t hlt
      have h2 := k2 (by simpa [Row.failed, hx] using hn)
      have h3 : exp (-place r e / e.1) ≤ r.row.last := by
        rw [← le_log_iff_exp_le (lt_of_le_of_lt hl hlt), div_le_iff₀ hb]; linarith
      simp only [Row.ExplainedBy, hx]
      simp only [Row.last, hx] at h1 h3
      exact ⟨h1, fun _ => h3⟩
    · simp only [Row.ExplainedBy, hx]
      intro hlt
      have := le_t ((start r hrow).mp (by simpa [Row.Says, hx] using hlt))
      simpa [Row.last, hx] using this

/-- The log-likelihood falls at least as fast as a line in every direction, the edge included. -/
lemma falls_away : ∃ C d, 0 < d ∧ ∀ (e : ℝ × ℝ × (Fin p → ℝ)) (H : PHRow p → ℝ), 0 ≤ e.1 →
    (∀ r ∈ rows, 0 ≤ H r ∧ (r.row.l < r.row.last →
      reach r.row * exp (place r e + e.1 * log r.row.last) / (1 + e.1) ≤ H r)) →
    (rows.map fun r => rowAt r e (H r)).sum ≤ C - d * ‖e‖ := by
  set F := fun e : ℝ × ℝ × (Fin p → ℝ) =>
    (rows.map fun r => r.row.n * offF r.row e.1 (place r e)).sum with hF
  have hnn : ∀ e, ∀ r ∈ rows, 0 ≤ r.row.n * offF r.row e.1 (place r e) := fun e r hrow =>
    mul_nonneg (h r hrow).1.le (offF_nonneg _ _ _)
  have hcont : Continuous F := by
    apply continuous_list_sum
    intro r _
    have hp : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => (e.1, place r e) := by
      unfold place
      have : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => e.2.2 ⬝ᵥ r.z := by
        unfold dotProduct; fun_prop
      fun_prop
    exact continuous_const.mul ((offF_continuous r.row).comp hp)
  have hscale : ∀ (t : ℝ) (e : ℝ × ℝ × (Fin p → ℝ)), 0 ≤ t → F (t • e) = t * F e := by
    intro t e ht
    rw [hF]
    simp only
    rw [← List.sum_map_mul_left]
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    have e1 : place r (t • e) = t * place r e := by
      show t * e.2.1 + (t • e.2.2) ⬝ᵥ r.z = _
      rw [smul_dotProduct, smul_eq_mul, place]; ring
    rw [e1]
    show r.row.n * offF r.row (t * e.1) (t * place r e) = _
    rw [offF_scale _ _ _ ht]; ring
  have hzero : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e.1 → F e = 0 → e = 0 := by
    intro e he hz
    refine direction_offF h hf hk hr ho he fun r hrow => ?_
    by_contra hne
    have hlt : 0 < r.row.n * offF r.row e.1 (place r e) :=
      mul_pos (h r hrow).1 (lt_of_le_of_ne (offF_nonneg _ _ _) (Ne.symm hne))
    have := List.sum_lt_sum (l := rows) (fun _ => (0:ℝ)) _ (hnn e) ⟨r, hrow, hlt⟩
    simp only [List.map_const', List.sum_replicate, smul_zero] at this
    exact absurd hz.symm (ne_of_lt this)
  obtain ⟨d, hd, fall⟩ := least_fall hcont hscale (fun e => List.sum_nonneg fun y hy => by
    obtain ⟨r, hrow, rfl⟩ := List.mem_map.mp hy; exact hnn e r hrow) hzero
  set N := (rows.map fun r => 2 * r.row.n).sum with hN'
  have hN : 0 ≤ N := List.sum_nonneg fun y hy => by
    obtain ⟨r, hrow, rfl⟩ := List.mem_map.mp hy; linarith [(h r hrow).1]
  set C := (rows.map fun r => |spare r.row|).sum
  obtain ⟨M, -, hlog⟩ := log_le_line hN (half_pos hd)
  refine ⟨C + M + d / 2, d / 2, half_pos hd, fun e H he hH => ?_⟩
  have k : (rows.map fun r => rowAt r e (H r)).sum ≤
      C + N * log (1 + e.1) - F e := by
    rw [le_sub_iff_add_le, hF, ← List.sum_map_mul_right, ← List.sum_map_add, ← List.sum_map_add]
    exact List.sum_le_sum fun r hrow => by
      linarith [rowAt_le (h r hrow) (hf r hrow) he (hH r hrow).1 (hH r hrow).2]
  have h2 := hlog (1 + e.1) (by linarith)
  have h3 := fall e he
  have h4 : e.1 ≤ ‖e‖ := (le_abs_self _).trans (norm_fst_le e)
  have h5 := mul_le_mul_of_nonneg_left h4 (half_pos hd).le
  linarith

/-- The points above any level are bounded. -/
lemma lik_bounded (K : ℝ) : ∃ R, ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 → K ≤ lik rows e → ‖e‖ ≤ R := by
  obtain ⟨C, d, hd, k⟩ := falls_away h hf hk hr ho
  refine ⟨(C - K) / d, fun e he hK => ?_⟩
  have := k e (fun r => exp (place r e) * r.row.watch e.1) he.le fun r hrow => by
    obtain ⟨-, hl, hlx, -⟩ := Row.ages (h r hrow) (hf r hrow)
    refine ⟨mul_nonneg (exp_pos _).le (watch_nonneg hl hlx he), fun hlt => ?_⟩
    have k := mul_le_mul_of_nonneg_left (watch_ge hl hlt he) (exp_pos (place r e)).le
    calc _ = exp (place r e) * (reach r.row * exp (e.1 * log r.row.last) / (1 + e.1)) := by
          rw [exp_add]; ring
      _ ≤ _ := k
  rw [le_div_iff₀ hd]
  have h2 : lik rows e ≤ C - d * ‖e‖ := this
  linarith

/-- If near the shape 0 all points are below some point, there is a best answer. -/
lemma phBest_of_shape {e1 : ℝ × ℝ × (Fin p → ℝ)} (h1 : 0 < e1.1)
    (low : ∀ R, ∃ b0, 0 < b0 ∧ ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 → ‖e‖ ≤ R →
      lik rows e1 ≤ lik rows e → b0 ≤ e.1) : ∃ a b g, IsPHBest rows a b g := by
  set K := lik rows e1 with hK
  obtain ⟨R, hR⟩ := lik_bounded h hf hk hr ho K
  obtain ⟨b0, hb0, low⟩ := low R
  set S := Metric.closedBall (0 : ℝ × ℝ × (Fin p → ℝ)) R ∩ {e | b0 ≤ e.1} with hS
  have hcomp : IsCompact S :=
    (isCompact_closedBall _ _).inter_right (isClosed_le continuous_const continuous_fst)
  have hin : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 < e.1 → K ≤ lik rows e → e ∈ S := fun e he hge =>
    ⟨mem_closedBall_zero_iff.mpr (hR e he hge), low e he (hR e he hge) hge⟩
  have hmem : e1 ∈ S := hin e1 h1 le_rfl
  have hsub : ∀ e ∈ S, 0 < e.1 := fun e he => lt_of_lt_of_le hb0 he.2
  have hcont : ContinuousOn (lik rows) S := by
    have hc := (ph_strict_followed h hf hk).concaveOn.continuousOn
      (isOpen_lt continuous_const continuous_fst)
    exact (hc.mono hsub).congr fun e he => (phLogLik_eq_lik h hf (hsub e he)).symm
  obtain ⟨e, he, hmax⟩ := hcomp.exists_isMaxOn ⟨e1, hmem⟩ hcont
  have hK1 : K ≤ lik rows e := hmax hmem
  refine ⟨_, _, _, phBest_of_lik h hf (hsub e he) fun e' he' => ?_⟩
  by_cases hlt : K ≤ lik rows e'
  · exact hmax (hin e' he' hlt)
  · exact (not_le.mp hlt).le.trans hK1

end

/-! ## Some unit was watched from the start -/

omit h hf in
lemma place_continuous (r : PHRow p) : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => place r e := by
  unfold place
  have : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => e.2.2 ⬝ᵥ r.z := by
    unfold dotProduct; fun_prop
  fun_prop

omit h hf in
lemma ball_bound {f : ℝ × ℝ × (Fin p → ℝ) → ℝ} (hc : Continuous f) (R : ℝ) :
    ∃ M, 0 < M ∧ ∀ e : ℝ × ℝ × (Fin p → ℝ), ‖e‖ ≤ R → |f e| ≤ M := by
  obtain ⟨M, hM⟩ := (isCompact_closedBall (0 : ℝ × ℝ × (Fin p → ℝ)) R).exists_bound_of_continuousOn
    hc.continuousOn
  exact ⟨|M| + 1, by positivity, fun e he =>
    (hM e (mem_closedBall_zero_iff.mpr he)).trans (by linarith [le_abs_self M])⟩

/-- **Some unit was watched from the start.** Failures at known ages and units still running, late entry, covariates of full
rank: there is a best answer exactly if no rule explains every row and the covariates do not separate the rows. -/
theorem ph_best_iff_from_start (hk : FullRank rows) (hs : ∃ r ∈ rows, r.row.Says ∧ r.row.l = 0) :
    (∃ a b g, IsPHBest rows a b g) ↔ ¬RuleExplains rows ∧ NotSeparated rows := by
  rw [notSeparated_iff hk]
  obtain ⟨r0, hrow0, hs0, hl0⟩ := hs
  refine ⟨fun hb => ⟨fun hr => none_if_rule_followed h hf ⟨r0, hrow0, hs0⟩ hr hb,
    fun ho => none_if_oneSided_followed h hf ho hb⟩, fun ⟨hr, ho⟩ => ?_⟩
  refine phBest_of_shape h hf hk hr ho (e1 := (1, 0, 0)) one_pos fun R => ?_
  set K := lik rows (1, 0, 0)
  obtain ⟨hn, hl, -, hs', -⟩ := Row.ages (h r0 hrow0) (hf r0 hrow0)
  have hx : 0 < r0.row.last := lt_of_le_of_lt hl (hs'.mp hs0)
  -- the parts that stay bounded
  have c1 : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => (rows.map fun r => rowAt r e 0).sum := by
    apply continuous_list_sum
    intro r _
    unfold rowAt
    have := place_continuous r
    fun_prop
  have c2 : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => place r0 e + e.1 * log r0.row.last := by
    have := place_continuous r0
    fun_prop
  obtain ⟨M1, hM1, k1⟩ := ball_bound c1 R
  obtain ⟨M2, -, k2⟩ := ball_bound c2 R
  refine ⟨r0.row.n * exp (-M2) / (M1 + |K|), by positivity, fun e he hR hK => ?_⟩
  have a1 : lik rows e ≤ (rows.map fun r => rowAt r e 0).sum +
      -(r0.row.n * (exp (place r0 e) * r0.row.watch e.1)) := by
    have aux : ∀ l : List (PHRow p), (∀ r ∈ l, r ∈ rows) → r0 ∈ l →
        (l.map fun r => rowAt r e (exp (place r e) * r.row.watch e.1)).sum ≤
          (l.map fun r => rowAt r e 0).sum + -(r0.row.n * (exp (place r0 e) * r0.row.watch e.1)) := by
      have one : ∀ r ∈ rows, rowAt r e (exp (place r e) * r.row.watch e.1) ≤ rowAt r e 0 := by
        intro r hrow
        obtain ⟨hn, hl, hlx, -⟩ := Row.ages (h r hrow) (hf r hrow)
        unfold rowAt
        have := mul_nonneg hn.le (mul_nonneg (exp_pos (place r e)).le (watch_nonneg hl hlx he))
        linarith
      intro l
      induction l with
      | nil => intro _ h'; exact absurd h' List.not_mem_nil
      | cons r' l ih =>
        intro hsub hmem
        simp only [List.map_cons, List.sum_cons]
        rcases List.mem_cons.mp hmem with h' | h'
        · rw [← h']
          have := List.sum_le_sum (l := l) fun r hr => one r (hsub r (List.mem_cons_of_mem _ hr))
          have e1 : rowAt r0 e (exp (place r0 e) * r0.row.watch e.1) =
              rowAt r0 e 0 + -(r0.row.n * (exp (place r0 e) * r0.row.watch e.1)) := by
            unfold rowAt; ring
          linarith
        · have := ih (fun r hr => hsub r (List.mem_cons_of_mem _ hr)) h'
          linarith [one r' (hsub r' List.mem_cons_self)]
    exact aux rows (fun _ h => h) hrow0
  have a2 : exp (place r0 e) * r0.row.watch e.1 =
      exp (place r0 e + e.1 * log r0.row.last) / e.1 := by
    unfold Row.watch
    rw [hl0, zero_rpow he.ne', sub_zero, rpow_def_of_pos hx, exp_add, mul_comm (log r0.row.last) e.1]
    ring
  rw [a2] at a1
  have a3 := (le_abs_self _).trans (k1 e hR)
  have a4 : exp (-M2) ≤ exp (place r0 e + e.1 * log r0.row.last) :=
    exp_le_exp.mpr (by linarith [neg_abs_le (place r0 e + e.1 * log r0.row.last), k2 e hR])
  have a5 : r0.row.n * (exp (-M2) / e.1) ≤ M1 + |K| := by
    have : r0.row.n * (exp (-M2) / e.1) ≤
        r0.row.n * (exp (place r0 e + e.1 * log r0.row.last) / e.1) := by gcongr
    linarith [neg_abs_le K]
  rw [div_le_iff₀ (by positivity)]
  rw [← mul_div_assoc, div_le_iff₀ he] at a5
  linarith

end

/-! ## Every unit came late -/

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hf : ∀ r ∈ rows, r.row.Followed)
  (hlate : ∀ r ∈ rows, r.row.Says → 0 < r.row.l)
include h hf hlate

/-- the hazard met in the time watched, between two bounds -/
lemma watch_two {r : PHRow p} (hrow : r ∈ rows) {b : ℝ} (hb : 0 < b) :
    0 ≤ r.row.len ∧ r.row.len * exp (b * r.row.mid) ≤ r.row.watch b ∧
    (r.row.Says → r.row.len * exp (b * r.row.mid) < r.row.watch b) ∧
    r.row.watch b ≤ r.row.len * (exp (b * r.row.mid) * cosh (b * r.row.len / 2)) := by
  by_cases hs : r.row.Says
  · have hl := hlate r hrow hs
    have hlx := (Row.ages (h r hrow) (hf r hrow)).2.2.2.1.mp hs
    have hL : 0 < r.row.len := sub_pos.mpr (log_lt_log hl hlx)
    have e := watch_late hl hlx (b := b) 0
    rw [mul_zero, neg_zero, exp_zero, mul_one, sub_zero] at e
    rw [e]
    have hz : 0 < b * r.row.len / 2 := by positivity
    have hE := exp_pos (b * r.row.mid)
    have k1 : b * r.row.len / 2 < sinh (b * r.row.len / 2) := self_lt_sinh_iff.mpr hz
    have k2 := sinh_le_mul_cosh hz.le
    have low : r.row.len * exp (b * r.row.mid) <
        2 * exp (b * r.row.mid) * sinh (b * r.row.len / 2) / b := by
      rw [lt_div_iff₀ hb]; nlinarith [mul_lt_mul_of_pos_left k1 hE]
    refine ⟨hL.le, low.le, fun _ => low, ?_⟩
    rw [div_le_iff₀ hb]; nlinarith [mul_le_mul_of_nonneg_left k2 hE.le]
  · have e := (unsaid h hf hrow hs).1
    refine ⟨?_, ?_, fun h' => absurd h' hs, ?_⟩ <;> simp [Row.len, Row.watch, e]

omit h hf hlate in
/-- a bound of the log-likelihood that is smooth at the edge -/
noncomputable def smoothLik (rows : List (PHRow p)) (k : Row → ℝ → ℝ) (c : ℝ) (kappa : Fin p → ℝ)
    (b : ℝ) : ℝ :=
  (rows.map fun r => rowAt r (b, c, kappa) (exp (c + kappa ⬝ᵥ r.z) * (r.row.len * k r.row b))).sum

omit h hf hlate in
lemma smooth_zero {k : Row → ℝ → ℝ} (hk0 : ∀ row, k row 0 = 1) (c : ℝ) (kappa : Fin p → ℝ) :
    smoothLik rows k c kappa 0 = edgeLik rows c kappa := by
  unfold smoothLik edgeLik
  refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
  simp only [rowAt, place, hk0, zero_mul, add_zero, mul_one, Row.len]

omit h hf hlate in
lemma smooth_deriv {k : Row → ℝ → ℝ} (hk1 : ∀ row, HasDerivAt (k row) row.mid 0) (c : ℝ)
    (kappa : Fin p → ℝ) : HasDerivAt (smoothLik rows k c kappa) (edgeSlope rows c kappa) 0 := by
  unfold smoothLik edgeSlope
  induction rows with
  | nil => simpa using hasDerivAt_const (0:ℝ) (0:ℝ)
  | cons r rows ih =>
    simp only [List.map_cons, List.sum_cons]
    refine HasDerivAt.add ?_ ih
    have h1 : HasDerivAt (fun b : ℝ => b * log r.row.last) (log r.row.last) 0 := by
      simpa using (hasDerivAt_id (0:ℝ)).mul_const (log r.row.last)
    have h2 := (((h1.const_add (c + kappa ⬝ᵥ r.z)).sub_const (log r.row.last)).const_mul
      r.row.failed).sub ((((hk1 r.row).const_mul r.row.len).const_mul
        (exp (c + kappa ⬝ᵥ r.z))).const_mul r.row.n)
    refine h2.congr_deriv ?_
    unfold Row.len Row.mid; ring

omit h hf hlate in
lemma low_k (row : Row) : HasDerivAt (fun b : ℝ => exp (b * row.mid)) row.mid 0 := by
  have h1 : HasDerivAt (fun b : ℝ => b * row.mid) row.mid 0 := by
    simpa using (hasDerivAt_id (0:ℝ)).mul_const row.mid
  simpa using h1.exp

omit h hf hlate in
lemma high_k (row : Row) :
    HasDerivAt (fun b : ℝ => exp (b * row.mid) * cosh (b * row.len / 2)) row.mid 0 := by
  have h2 : HasDerivAt (fun b : ℝ => b * row.len / 2) (row.len / 2) 0 := by
    simpa using ((hasDerivAt_id (0:ℝ)).mul_const row.len).div_const 2
  refine ((low_k row).mul h2.cosh).congr_deriv ?_
  simp

/-- The log-likelihood lies between two functions that are smooth at the edge. -/
lemma lik_between (c : ℝ) (kappa : Fin p → ℝ) {b : ℝ} (hb : 0 < b) :
    smoothLik rows (fun row b => exp (b * row.mid) * cosh (b * row.len / 2)) c kappa b ≤
        lik rows (b, c, kappa) ∧
      lik rows (b, c, kappa) ≤ smoothLik rows (fun row b => exp (b * row.mid)) c kappa b := by
  constructor
  · refine List.sum_le_sum fun r hrow => ?_
    obtain ⟨-, -, -, k⟩ := watch_two h hf hlate hrow hb
    have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left k
      (exp_pos (c + kappa ⬝ᵥ r.z)).le) (h r hrow).1.le
    unfold rowAt place
    simp only
    linarith
  · refine List.sum_le_sum fun r hrow => ?_
    obtain ⟨-, k, -⟩ := watch_two h hf hlate hrow hb
    have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left k
      (exp_pos (c + kappa ⬝ᵥ r.z)).le) (h r hrow).1.le
    unfold rowAt place
    simp only
    linarith

lemma lik_to_edge (c : ℝ) (kappa : Fin p → ℝ) :
    Tendsto (fun b => lik rows (b, c, kappa)) (𝓝[>] 0) (𝓝 (edgeLik rows c kappa)) := by
  have e1 := ((smooth_deriv (rows := rows) high_k c kappa).continuousAt.tendsto).mono_left
    (nhdsWithin_le_nhds (s := Ioi 0))
  have e2 := ((smooth_deriv (rows := rows) low_k c kappa).continuousAt.tendsto).mono_left
    (nhdsWithin_le_nhds (s := Ioi 0))
  rw [smooth_zero (fun row => by simp)] at e1 e2
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' e1 e2 ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with b hb using (lik_between h hf hlate c kappa hb).1
  · filter_upwards [self_mem_nhdsWithin] with b hb using (lik_between h hf hlate c kappa hb).2

/-- **A check of `edgeLik`.** It is the limit of the log-likelihood of `WeibullPH` as the shape goes to 0 while
`beta * alpha ^ (-beta) = exp c`. -/
theorem edge_is_limit (c : ℝ) (kappa : Fin p → ℝ) :
    Tendsto (fun b => phLogLik rows (scaleOf (b, c)) b kappa) (𝓝[>] 0) (𝓝 (edgeLik rows c kappa)) := by
  refine (lik_to_edge h hf hlate c kappa).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with b hb
  exact (phLogLik_eq_lik h hf (e := (b, c, kappa)) hb).symm

/-- **A check of `edgeSlope`.** It is the slope of the log-likelihood of `WeibullPH` in the shape at the edge. -/
theorem edgeSlope_is_slope (c : ℝ) (kappa : Fin p → ℝ) :
    Tendsto (fun b => (phLogLik rows (scaleOf (b, c)) b kappa - edgeLik rows c kappa) / b) (𝓝[>] 0)
      (𝓝 (edgeSlope rows c kappa)) := by
  have sl : ∀ k : Row → ℝ → ℝ, (∀ row, k row 0 = 1) → (∀ row, HasDerivAt (k row) row.mid 0) →
      Tendsto (fun b => (smoothLik rows k c kappa b - edgeLik rows c kappa) / b) (𝓝[>] 0)
        (𝓝 (edgeSlope rows c kappa)) := by
    intro k k0 k1
    have hsub : Ioi (0:ℝ) ⊆ {0}ᶜ := fun t ht => ne_of_gt ht
    have := (hasDerivAt_iff_tendsto_slope_zero.mp (smooth_deriv (rows := rows) k1 c kappa)).mono_left
      (nhdsWithin_mono (0:ℝ) hsub)
    refine this.congr fun b => ?_
    rw [zero_add, smooth_zero k0, smul_eq_mul, inv_mul_eq_div]
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le'
    (sl (fun row b => exp (b * row.mid) * cosh (b * row.len / 2)) (fun row => by simp) high_k)
    (sl (fun row b => exp (b * row.mid)) (fun row => by simp) low_k) ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with b hb
    have hb : 0 < b := hb
    rw [phLogLik_eq_lik h hf (e := (b, c, kappa)) hb]
    have := (lik_between h hf hlate c kappa hb).1
    gcongr
  · filter_upwards [self_mem_nhdsWithin] with b hb
    have hb : 0 < b := hb
    rw [phLogLik_eq_lik h hf (e := (b, c, kappa)) hb]
    have := (lik_between h hf hlate c kappa hb).2
    gcongr

omit h hf hlate in
/-- At the best law of the edge the slopes along the edge are 0. -/
lemma edge_flat {c : ℝ} {kappa : Fin p → ℝ} (hbest : IsEdgeBest rows c kappa) (dc : ℝ)
    (dk : Fin p → ℝ) : (rows.map fun r => (r.row.failed - r.row.n *
      (exp (c + kappa ⬝ᵥ r.z) * r.row.len)) * (dc + dk ⬝ᵥ r.z)).sum = 0 := by
  have der : HasDerivAt (fun t : ℝ => edgeLik rows (c + t * dc) (kappa + t • dk))
      (rows.map fun r => (r.row.failed - r.row.n *
        (exp (c + kappa ⬝ᵥ r.z) * r.row.len)) * (dc + dk ⬝ᵥ r.z)).sum 0 := by
    clear hbest
    unfold edgeLik
    induction rows with
    | nil => simpa using hasDerivAt_const (0:ℝ) (0:ℝ)
    | cons r rows ih =>
      simp only [List.map_cons, List.sum_cons]
      refine HasDerivAt.add ?_ ih
      have e : (fun t : ℝ => c + t * dc + (kappa + t • dk) ⬝ᵥ r.z) =
          fun t => c + kappa ⬝ᵥ r.z + t * (dc + dk ⬝ᵥ r.z) := by
        funext t; rw [add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
      have h1 : HasDerivAt (fun t : ℝ => c + t * dc + (kappa + t • dk) ⬝ᵥ r.z) (dc + dk ⬝ᵥ r.z) 0 := by
        rw [e]
        simpa using ((hasDerivAt_id (0:ℝ)).mul_const (dc + dk ⬝ᵥ r.z)).const_add (c + kappa ⬝ᵥ r.z)
      refine (((h1.sub_const (log r.row.last)).const_mul r.row.failed).sub
        ((h1.exp.mul_const (log r.row.last - log r.row.l)).const_mul r.row.n)).congr_deriv ?_
      unfold Row.len
      simp only [zero_mul, zero_smul, add_zero]; ring
  have hmax : IsLocalMax (fun t : ℝ => edgeLik rows (c + t * dc) (kappa + t • dk)) 0 := by
    refine Filter.Eventually.of_forall fun t => ?_
    simpa using hbest (c + t * dc) (kappa + t • dk)
  exact hmax.hasDerivAt_eq_zero der

/-- If the log-likelihood does not rise from the best law of the edge, it is below it everywhere. -/
lemma below_edge (hs : ∃ r ∈ rows, r.row.Says) {c0 : ℝ} {k0 : Fin p → ℝ}
    (hbest : IsEdgeBest rows c0 k0) (hsl : edgeSlope rows c0 k0 ≤ 0) {e : ℝ × ℝ × (Fin p → ℝ)}
    (hb : 0 < e.1) : lik rows e < edgeLik rows c0 k0 := by
  have flat := edge_flat hbest (e.2.1 - c0) (e.2.2 - k0)
  have split : (rows.map fun r => (r.row.failed * (c0 + k0 ⬝ᵥ r.z - log r.row.last) -
        r.row.n * (exp (c0 + k0 ⬝ᵥ r.z) * (log r.row.last - log r.row.l))) +
      ((r.row.failed - r.row.n * (exp (c0 + k0 ⬝ᵥ r.z) * r.row.len)) *
        (e.2.1 - c0 + (e.2.2 - k0) ⬝ᵥ r.z) + e.1 * (r.row.failed * log r.row.last -
        r.row.n * (exp (c0 + k0 ⬝ᵥ r.z) * ((log r.row.last ^ 2 - log r.row.l ^ 2) / 2))))).sum =
      edgeLik rows c0 k0 + e.1 * edgeSlope rows c0 k0 := by
    rw [List.sum_map_add, List.sum_map_add, flat, zero_add, List.sum_map_mul_left]; rfl
  have k : lik rows e < edgeLik rows c0 k0 + e.1 * edgeSlope rows c0 k0 := by
    rw [← split]
    have one : ∀ r ∈ rows, ∀ W, r.row.len * exp (e.1 * r.row.mid) ≤ W →
        rowAt r e (exp (place r e) * W) ≤
        (r.row.failed * (c0 + k0 ⬝ᵥ r.z - log r.row.last) -
          r.row.n * (exp (c0 + k0 ⬝ᵥ r.z) * (log r.row.last - log r.row.l))) +
        ((r.row.failed - r.row.n * (exp (c0 + k0 ⬝ᵥ r.z) * r.row.len)) *
          (e.2.1 - c0 + (e.2.2 - k0) ⬝ᵥ r.z) + e.1 * (r.row.failed * log r.row.last -
          r.row.n * (exp (c0 + k0 ⬝ᵥ r.z) * ((log r.row.last ^ 2 - log r.row.l ^ 2) / 2)))) := by
      intro r hrow W hW
      have hn := (h r hrow).1
      have hL := (watch_two h hf hlate hrow hb).1
      have ew : e.2.1 - c0 + (e.2.2 - k0) ⬝ᵥ r.z = place r e - (c0 + k0 ⬝ᵥ r.z) := by
        rw [sub_dotProduct, place]; ring
      have em : (log r.row.last ^ 2 - log r.row.l ^ 2) / 2 = r.row.len * r.row.mid := by
        unfold Row.len Row.mid; ring
      have el : log r.row.last - log r.row.l = r.row.len := rfl
      rw [ew, em, el]
      unfold rowAt
      generalize c0 + k0 ⬝ᵥ r.z = w0
      generalize place r e = w
      have t1 : exp w0 * (1 + (w - w0 + e.1 * r.row.mid)) ≤ exp w * exp (e.1 * r.row.mid) := by
        rw [← exp_add, show w + e.1 * r.row.mid = w0 + (w - w0 + e.1 * r.row.mid) by ring,
          exp_add w0]
        exact mul_le_mul_of_nonneg_left (by linarith [add_one_le_exp (w - w0 + e.1 * r.row.mid)])
          (exp_pos w0).le
      have t2 := mul_le_mul_of_nonneg_left t1 (mul_nonneg hn.le hL)
      have t3 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hW (exp_pos w).le) hn.le
      linarith
    obtain ⟨r, hrow, hs⟩ := hs
    refine List.sum_lt_sum _ _ (fun r hrow => one r hrow _ (watch_two h hf hlate hrow hb).2.1)
      ⟨r, hrow, ?_⟩
    have k1 := one r hrow _ le_rfl
    have k2 := mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_left
      ((watch_two h hf hlate hrow hb).2.2.1 hs) (exp_pos (place r e))) (h r hrow).1
    refine lt_of_lt_of_le ?_ k1
    unfold rowAt
    linarith
  have := mul_nonpos_of_nonneg_of_nonpos hb.le hsl
  linarith

omit h hf hlate in
/-- A continuous function that falls at least as fast as a line in every direction has a highest value. -/
lemma highest_of_fall {f : ℝ × (Fin p → ℝ) → ℝ} (hcont : Continuous f) {C d : ℝ} (hd : 0 < d)
    (bound : ∀ q, f q ≤ C - d * ‖q‖) : ∃ q, ∀ q', f q' ≤ f q := by
  have hin : ∀ q : ℝ × (Fin p → ℝ), f 0 ≤ f q →
      q ∈ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) ((C - f 0) / d) := by
    intro q hq
    rw [mem_closedBall_zero_iff, le_div_iff₀ hd]
    linarith [bound q]
  have hne : (Metric.closedBall (0 : ℝ × (Fin p → ℝ)) ((C - f 0) / d)).Nonempty := ⟨0, hin 0 le_rfl⟩
  obtain ⟨q, -, hmax⟩ := (isCompact_closedBall (0 : ℝ × (Fin p → ℝ)) _).exists_isMaxOn hne
    hcont.continuousOn
  have h0 : f 0 ≤ f q := hmax (hin 0 le_rfl)
  refine ⟨q, fun q' => ?_⟩
  by_cases hlt : f 0 ≤ f q'
  · exact hmax (hin q' hlt)
  · exact (not_le.mp hlt).le.trans h0

/-- The edge has a best law. -/
lemma edge_has_best (hk : FullRank rows) (hr : ¬RuleExplains rows) (ho : ¬OneSided rows) :
    ∃ c kappa, IsEdgeBest rows c kappa := by
  obtain ⟨C, d, hd, k⟩ := falls_away h hf hk hr ho
  have bound : ∀ q : ℝ × (Fin p → ℝ), edgeLik rows q.1 q.2 ≤ C - d * ‖q‖ := by
    intro q
    have k1 := k (0, q.1, q.2) (fun r => exp (place r (0, q.1, q.2)) * r.row.len) le_rfl
      fun r hrow => by
        have hL := (watch_two h hf hlate hrow one_pos).1
        refine ⟨mul_nonneg (exp_pos _).le hL, fun hlt => ?_⟩
        have hl := hlate r hrow ((Row.ages (h r hrow) (hf r hrow)).2.2.2.1.mpr hlt)
        have hre : reach r.row ≤ r.row.len := by
          unfold reach; rw [ite_eq_right hl.ne']; exact min_le_right _ _
        simp only [zero_mul, add_zero, div_one]
        rw [mul_comm]
        exact mul_le_mul_of_nonneg_left hre (exp_pos _).le
    have e1 : ‖((0:ℝ), q.1, q.2)‖ = ‖q‖ := by
      rw [Prod.norm_def, norm_zero]; exact max_eq_right (norm_nonneg _)
    rw [e1] at k1
    refine le_trans (le_of_eq ?_) k1
    unfold edgeLik
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    simp only [rowAt, place, zero_mul, add_zero, Row.len]
  have hcont : Continuous fun q : ℝ × (Fin p → ℝ) => edgeLik rows q.1 q.2 := by
    unfold edgeLik
    apply continuous_list_sum
    intro r _
    have : Continuous fun q : ℝ × (Fin p → ℝ) => q.2 ⬝ᵥ r.z := by unfold dotProduct; fun_prop
    fun_prop
  obtain ⟨q, hq⟩ := highest_of_fall hcont hd bound
  exact ⟨q.1, q.2, fun c' k' => hq (c', k')⟩

/-- **Every unit came late.** Failures at known ages and units still running, covariates of full rank: there is a best
answer exactly if no rule explains every row, the covariates do not separate the rows, and the log-likelihood rises from the best law
whose hazard is constant in the log of the age. -/
theorem ph_best_iff_late (hk : FullRank rows) : (∃ a b g, IsPHBest rows a b g) ↔
    ¬RuleExplains rows ∧ NotSeparated rows ∧ RisesFromEdge rows := by
  rw [notSeparated_iff hk]
  have hs := rank_says hk
  constructor
  · intro hbest
    have hr : ¬RuleExplains rows := fun hr => none_if_rule_followed h hf hs hr hbest
    have ho : ¬OneSided rows := fun ho => none_if_oneSided_followed h hf ho hbest
    refine ⟨hr, ho, ?_⟩
    obtain ⟨c0, k0, he⟩ := edge_has_best h hf hlate hk hr ho
    refine ⟨c0, k0, he, ?_⟩
    by_contra hsl
    obtain ⟨a, b, g, hbest⟩ := hbest
    have k1 := below_edge h hf hlate hs he (not_lt.mp hsl) (e := (b, log (b * a ^ (-b)), g)) hbest.2.1
    obtain ⟨b', h2, hb'⟩ := (((lik_to_edge h hf hlate c0 k0).eventually_const_lt k1).and
      (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
    exact absurd (lik_of_phBest h hf hbest (e := (b', c0, k0)) hb') (not_le.mpr h2)
  · rintro ⟨hr, ho, c0, k0, he, hsl⟩
    set E := edgeLik rows c0 k0 with hE
    -- a law higher than the edge
    obtain ⟨b1, hb1, h1⟩ : ∃ b1, 0 < b1 ∧ E < lik rows (b1, c0, k0) := by
      have k := (edgeSlope_is_slope h hf hlate c0 k0).eventually_const_lt hsl
      obtain ⟨b1, h1, hb1⟩ := (k.and (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
      have hb1 : 0 < b1 := hb1
      refine ⟨b1, hb1, ?_⟩
      rw [phLogLik_eq_lik h hf (e := (b1, c0, k0)) hb1] at h1
      have := (div_pos_iff_of_pos_right hb1).mp h1
      linarith
    refine phBest_of_shape h hf hk hr ho (e1 := (b1, c0, k0)) hb1 fun R => ?_
    -- near the edge no point is much higher than the edge
    have c1 : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => (rows.map fun r =>
        |r.row.failed * log r.row.last| +
          r.row.n * (exp (place r e) * (r.row.len * |r.row.mid|))).sum := by
      apply continuous_list_sum
      intro r _
      have := place_continuous r
      fun_prop
    obtain ⟨M, hM, k1⟩ := ball_bound c1 R
    refine ⟨(lik rows (b1, c0, k0) - E) / M, div_pos (sub_pos.mpr h1) hM, fun e hb hR hK => ?_⟩
    have k2 : lik rows e ≤ edgeLik rows e.2.1 e.2.2 + e.1 * (rows.map fun r =>
        |r.row.failed * log r.row.last| +
          r.row.n * (exp (place r e) * (r.row.len * |r.row.mid|))).sum := by
      unfold edgeLik
      rw [← List.sum_map_mul_left, ← List.sum_map_add]
      refine List.sum_le_sum fun r hrow => ?_
      obtain ⟨hL, k, -⟩ := watch_two h hf hlate hrow hb
      have hn := (h r hrow).1
      have hw := exp_pos (place r e)
      have k3 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left k hw.le) hn.le
      have k4 : 1 - e.1 * |r.row.mid| ≤ exp (e.1 * r.row.mid) := by
        have := add_one_le_exp (e.1 * r.row.mid)
        nlinarith [mul_le_mul_of_nonneg_left (neg_abs_le r.row.mid) hb.le]
      have k5 := mul_le_mul_of_nonneg_left k4 (mul_nonneg (mul_nonneg hn.le hw.le) hL)
      have k6 := mul_le_mul_of_nonneg_left (le_abs_self (r.row.failed * log r.row.last)) hb.le
      have e1 : e.2.1 + e.2.2 ⬝ᵥ r.z = place r e := rfl
      have e2 : log r.row.last - log r.row.l = r.row.len := rfl
      rw [e1, e2]
      unfold rowAt
      linarith
    have k3 := he e.2.1 e.2.2
    have k4 := mul_le_mul_of_nonneg_left ((le_abs_self _).trans (k1 e hR)) hb.le
    rw [div_le_iff₀ hM]
    linarith

end

end Surpyval

#print axioms Surpyval.ph_best_iff_from_start
#print axioms Surpyval.edge_is_limit
#print axioms Surpyval.edgeSlope_is_slope
#print axioms Surpyval.ph_best_iff_late
