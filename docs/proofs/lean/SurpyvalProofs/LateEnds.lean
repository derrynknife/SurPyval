import SurpyvalProofs.LateSearch
import SurpyvalProofs.CeilingRows

/-!
# The two ends for the search

Lemma 2 of `docs/proofs/weibull_direct_late.rst`: a shape that is not below the best one (`late_upper_end`), and one that is not above it, with units watched from the start (`late_lower_end_start`, `late_lower_end_page`) and with all units late
(`late_lower_end_late`). `m` is `meanLogAge rows`, the centre of the page, and `L` the largest log age at the end.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-- `(v - 1) exp v` -/
noncomputable def psiOf (v : ℝ) : ℝ := (v - 1) * exp v

lemma hasDeriv_psiOf (v : ℝ) : HasDerivAt psiOf (v * exp v) v :=
  (((hasDerivAt_id v).sub_const 1).mul (hasDerivAt_exp v)).congr_deriv (by simp only [id]; ring)

lemma psiOf_up : MonotoneOn psiOf (Set.Ici 0) := monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun v _ => (hasDeriv_psiOf v).continuousAt.continuousWithinAt)
  (fun v _ => (hasDeriv_psiOf v).differentiableAt.differentiableWithinAt) fun v hv => by
    rw [(hasDeriv_psiOf v).deriv]; exact mul_nonneg (interior_subset hv) (exp_pos v).le

lemma psiOf_ge (v : ℝ) : -1 ≤ psiOf v := by
  have k := add_one_le_exp (-v)
  have e : exp v * exp (-v) = 1 := by rw [← exp_add]; simp
  unfold psiOf; nlinarith [exp_pos v]

lemma psiOf_nonpos {v : ℝ} (h : v ≤ 1) : psiOf v ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) (exp_pos v).le

/-- `(v - 1) exp v + 1` is at most `v ^ 2 exp v / 2` from 0 on. -/
lemma psiOf_le {v : ℝ} (h : 0 ≤ v) : psiOf v + 1 ≤ v ^ 2 * exp v / 2 := by
  have d : ∀ v, HasDerivAt (fun v => v ^ 2 * exp v / 2 - psiOf v) (v ^ 2 * exp v / 2) v := fun v => by
    refine ((((hasDerivAt_pow 2 v).mul (hasDerivAt_exp v)).div_const 2).sub (hasDeriv_psiOf v)).congr_deriv ?_
    push_cast; ring
  have m : MonotoneOn (fun v => v ^ 2 * exp v / 2 - psiOf v) (Set.Ici 0) := monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun v _ => (d v).continuousAt.continuousWithinAt)
    (fun v _ => (d v).differentiableAt.differentiableWithinAt) fun v _ => by rw [(d v).deriv]; positivity
  have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr h) h
  simp only [psiOf] at this ⊢
  norm_num at this
  linarith

/-- what an age adds to the equation: `psiOf` at `b (log x - m)`, and 0 for the age 0 -/
noncomputable def ageAdds (m b x : ℝ) : ℝ := if x = 0 then 0 else psiOf (b * (log x - m))

/-- The number of units. -/
noncomputable def unitsOf (rows : List Row) : ℝ := (rows.map fun row => if row.l < row.last then row.n else 0).sum
/-- The number that end at the log age `L`. -/
noncomputable def unitsAt (rows : List Row) (L : ℝ) : ℝ := (rows.map fun row => if row.l < row.last ∧ log row.last = L then row.n else 0).sum
/-- The number watched from the start. -/
noncomputable def unitsStart (rows : List Row) : ℝ := (rows.map fun row => if row.l < row.last ∧ row.l = 0 then row.n else 0).sum

section Rows

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

include h hf hd

/-- `F` in sums over the rows. -/
lemma lateF_sum {b : ℝ} (hb : 0 < b) : lateF rows b * total rows b = exp (b * meanLogAge rows) / b ^ 2 *
    (rows.map fun row => row.n * (ageAdds (meanLogAge rows) b row.last - ageAdds (meanLogAge rows) b row.l)).sum := by
  obtain ⟨f1, f2, f3⟩ := watch_facts h hf hd hb
  set m := meanLogAge rows with hm
  -- the slope of `total`, in two ways
  have d1 : HasDerivAt (total rows) (tiltInt (watchMeasure rows) (fun x => x) 1 b) b := by
    refine (hasDeriv_tiltInt f1 0).congr_of_eventuallyEq ?_
    filter_upwards [eventually_gt_nhds hb] with c hc
    exact (watch_facts h hf hd hc).2.1.symm
  have dpow : ∀ x, 0 ≤ x → x ^ b * (b * log x - 1) = exp (b * m) * ageAdds m b x + b * m * x ^ b := fun x hx => by
    unfold ageAdds
    split_ifs with h0
    · rw [h0, zero_rpow hb.ne']; ring
    · have hx : 0 < x := lt_of_le_of_ne hx (Ne.symm h0)
      have e : x ^ b = exp (b * m) * exp (b * (log x - m)) := by rw [rpow_def_of_pos hx, ← exp_add]; ring_nf
      rw [e]; unfold psiOf; ring
  have drow : ∀ row ∈ rows, HasDerivAt (fun b => row.n * row.watch b) (exp (b * m) / b ^ 2 * (row.n * (ageAdds m b row.last - ageAdds m b row.l)) + m * (row.n * row.watch b)) b := by
    intro row hr
    obtain ⟨-, hl, hlx, -⟩ := Row.ages (h row hr) (hf row hr)
    have hx := hl.trans hlx
    refine ((((hasDeriv_power hx hb).sub (hasDeriv_power hl hb)).div (hasDerivAt_id b) hb.ne').const_mul row.n).congr_deriv ?_
    have a1 := dpow row.last hx
    have a2 := dpow row.l hl
    unfold Row.watch
    simp only [Pi.sub_apply, id]
    field_simp
    linear_combination row.n * (a1 - a2)
  have d2 : HasDerivAt (total rows) (exp (b * m) / b ^ 2 * (rows.map fun row => row.n * (ageAdds m b row.last - ageAdds m b row.l)).sum + m * total rows b) b := by
    have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → HasDerivAt (total l)
        (exp (b * m) / b ^ 2 * (l.map fun row => row.n * (ageAdds m b row.last - ageAdds m b row.l)).sum + m * total l b) b := by
      intro l
      induction l with
      | nil =>
        intro _
        have e : total [] = fun _ => (0:ℝ) := by funext b; simp [total]
        rw [e]; exact (hasDerivAt_const b (0:ℝ)).congr_deriv (by simp)
      | cons row l ih =>
        intro hl
        have := (drow row (hl row List.mem_cons_self)).add (ih fun r hr => hl r (List.mem_cons_of_mem _ hr))
        have e : total (row :: l) = fun b => row.n * row.watch b + total l b := by funext b; unfold total; rw [List.map_cons, List.sum_cons]
        rw [e]
        refine this.congr_deriv ?_
        rw [List.map_cons, List.sum_cons]; ring
    exact key rows fun _ h => h
  have e := d1.unique d2
  unfold lateF tiltMean
  rw [f2] at f3 ⊢
  rw [sub_mul, div_mul_cancel₀ _ f3.ne', e]; ring

/-- `F` has the sign of the sum. -/
lemma lateF_sign {b : ℝ} (hb : 0 < b) :
    (0 ≤ (rows.map fun row => row.n * (ageAdds (meanLogAge rows) b row.last - ageAdds (meanLogAge rows) b row.l)).sum → 0 ≤ lateF rows b) ∧
      ((rows.map fun row => row.n * (ageAdds (meanLogAge rows) b row.last - ageAdds (meanLogAge rows) b row.l)).sum ≤ 0 → lateF rows b ≤ 0) := by
  have e := lateF_sum h hf hd hb
  have hT := total_pos h hf hd hb
  have p : 0 < exp (b * meanLogAge rows) / b ^ 2 := by positivity
  constructor
  · intro hs
    have : 0 ≤ lateF rows b * total rows b := by rw [e]; exact mul_nonneg p.le hs
    exact nonneg_of_mul_nonneg_left this hT
  · intro hs
    have : lateF rows b * total rows b ≤ 0 := by rw [e]; exact mul_nonpos_of_nonneg_of_nonpos p.le hs
    by_contra hcon
    exact absurd this (not_le.mpr (mul_pos (not_le.mp hcon) hT))

/-- The best shape is not above a shape at which `F` is not below 0, and the other way round. -/
lemma best_side {a r : ℝ} (hbest : IsBest rows a r) {b : ℝ} (hb : 0 < b) : (0 ≤ lateF rows b → r ≤ b) ∧ (lateF rows b ≤ 0 → b ≤ r) := by
  obtain ⟨hr0, hr⟩ := (late_shape_iff h hf hd r).mp ⟨a, hbest⟩
  have mono : StrictMonoOn (lateF rows) (Set.Ioi 0) := by
    have dF : ∀ c, 0 < c → HasDerivAt (lateF rows) (tiltVar (watchMeasure rows) (fun x => x) c) c := fun c hc =>
      (hasDeriv_tiltMean (watch_facts h hf hd hc).1 (watch_facts h hf hd hc).2.2).sub_const _
    refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun c hc => (dF c hc).continuousAt.continuousWithinAt) fun c hc => ?_
    rw [interior_Ioi] at hc
    rw [(dF c hc).deriv]
    exact tiltVar_pos (watch_facts h hf hd hc).1 (watch_facts h hf hd hc).2.2 (watch_not_const h hf hd)
  constructor
  · intro hF; by_contra hcon
    have := mono hb hr0 (not_le.mp hcon)
    linarith
  · intro hF; by_contra hcon
    have := mono hr0 hb (not_le.mp hcon)
    linarith

omit hd in
lemma row_zero {row : Row} (hr : row ∈ rows) (hs : ¬row.l < row.last) : row.l = row.last :=
  le_antisymm (Row.ages (h row hr) (hf row hr)).2.2.1 (not_lt.mp hs)

/-- **Lemma 2, the upper end.** `L` is a log age at the end, on the page the largest, and `a ≥ 0` not below any log age of entry, from the centre on, of the units that end at it. If `(c M - 1) e^(c M) - (c a - 1) e^(c a)` is at least the number of units over the number of
those that end at `L`, with `M = L - m`, the best shape is at most `c`. -/
theorem late_upper_end {a0 r : ℝ} (hbest : IsBest rows a0 r) {L a c : ℝ} (ha : 0 ≤ a)
    (haL : ∀ row ∈ rows, row.l < row.last → log row.last = L → row.l ≠ 0 → log row.l - meanLogAge rows ≤ a) (hc : 0 < c)
    (h4 : unitsOf rows ≤ unitsAt rows L * (psiOf (c * (L - meanLogAge rows)) - psiOf (c * a))) : r ≤ c := by
  set m := meanLogAge rows
  refine (best_side h hf hd hbest hc).1 ((lateF_sign h hf hd hc).1 ?_)
  set D := psiOf (c * (L - m)) - psiOf (c * a)
  have cl : 0 ≤ c * a := mul_nonneg hc.le ha
  have low : (rows.map fun row => (if row.l < row.last ∧ log row.last = L then row.n else 0) * D + (if row.l < row.last then row.n else 0) * -1).sum ≤
      (rows.map fun row => row.n * (ageAdds m c row.last - ageAdds m c row.l)).sum := by
    refine List.sum_le_sum fun row hr => ?_
    obtain ⟨hn, hl, hlx, -⟩ := Row.ages (h row hr) (hf row hr)
    by_cases hs : row.l < row.last
    · have hx : 0 < row.last := hl.trans_lt hs
      have e1 : ageAdds m c row.last = psiOf (c * (log row.last - m)) := by unfold ageAdds; rw [ite_eq_right hx.ne']
      -- an entry takes away at most as much as its place allows
      have en : ageAdds m c row.l ≤ 0 ∨ (0 ≤ c * (log row.l - m) ∧ ageAdds m c row.l = psiOf (c * (log row.l - m)) ∧ row.l ≠ 0) := by
        unfold ageAdds; split_ifs with h0
        · exact Or.inl le_rfl
        · rcases le_total 0 (c * (log row.l - m)) with h2 | h2
          · exact Or.inr ⟨h2, rfl, h0⟩
          · exact Or.inl (psiOf_nonpos (by linarith))
      rw [ite_eq_left hs]
      by_cases hL' : log row.last = L
      · rw [ite_eq_left ⟨hs, hL'⟩]
        have k : D - 1 ≤ ageAdds m c row.last - ageAdds m c row.l := by
          rw [e1, hL']
          rcases en with h2 | ⟨h2, h3, h5⟩
          · have := psiOf_ge (c * a); simp only [D]; linarith
          · rw [h3]
            have := psiOf_up (mem_Ici.mpr h2) (mem_Ici.mpr cl) (mul_le_mul_of_nonneg_left (haL row hr hs hL' h5) hc.le)
            simp only [D]; linarith
        have := mul_le_mul_of_nonneg_left k hn.le
        linarith
      · rw [ite_eq_right (fun h => hL' h.2)]
        have k : -1 ≤ ageAdds m c row.last - ageAdds m c row.l := by
          rw [e1]
          rcases en with h2 | ⟨h2, h3, h5⟩
          · linarith [psiOf_ge (c * (log row.last - m))]
          · have hle : c * (log row.l - m) ≤ c * (log row.last - m) :=
              mul_le_mul_of_nonneg_left (by linarith [log_le_log (lt_of_le_of_ne hl (Ne.symm h5)) hlx]) hc.le
            rw [h3]; linarith [psiOf_up (mem_Ici.mpr h2) (mem_Ici.mpr (h2.trans hle)) hle]
        have := mul_le_mul_of_nonneg_left k hn.le
        linarith
    · rw [ite_eq_right hs, ite_eq_right (fun h => hs h.1), row_zero h hf hr hs]; simp
  refine le_trans ?_ low
  rw [List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_right]
  change 0 ≤ unitsAt rows L * D + unitsOf rows * -1
  linarith

/-- The mean log age of the failures is between the ends. -/
lemma mean_within {al M : ℝ} (hw : Within rows al M) : al ≤ meanLogAge rows ∧ meanLogAge rows ≤ M := by
  have hD := failedWeight_pos h hf hd
  have term : ∀ row ∈ rows, row.failed * al ≤ row.failed * log row.last ∧ row.failed * log row.last ≤ row.failed * M := fun row hr => by
    obtain ⟨-, -, -, hs, h0, h1⟩ := Row.ages (h row hr) (hf row hr)
    rcases h0.eq_or_lt with e | h0
    · rw [← e]; simp
    · obtain ⟨k1, k2, -⟩ := hw row hr (hs.mp (h1 h0))
      exact ⟨mul_le_mul_of_nonneg_left k2 h0.le, mul_le_mul_of_nonneg_left k1 h0.le⟩
  unfold meanLogAge
  constructor
  · rw [le_div_iff₀ hD]
    have := List.sum_le_sum fun row hr => (term row hr).1
    rw [List.sum_map_mul_right] at this; unfold failedWeight; linarith
  · rw [div_le_iff₀ hD]
    have := List.sum_le_sum fun row hr => (term row hr).2
    rw [List.sum_map_mul_right] at this; unfold failedWeight; linarith

/-- **Lemma 2, the lower end with units from the start.** If `(b M) ^ 2 e^(b R)` is at most twice the share of the units that were watched from the start, the best shape is at least `b`. -/
theorem late_lower_end_start {a0 r : ℝ} (hbest : IsBest rows a0 r) {al L b : ℝ} (hw : Within rows al L) (hb : 0 < b)
    (hsmall : unitsOf rows * ((b * (L - meanLogAge rows)) ^ 2 * exp (b * (L - al))) ≤ 2 * unitsStart rows) : b ≤ r := by
  obtain ⟨m1, m2⟩ := mean_within h hf hd hw
  set m := meanLogAge rows
  refine (best_side h hf hd hbest hb).2 ((lateF_sign h hf hd hb).2 ?_)
  set T := psiOf (b * (L - m)) + 1
  have hv : 0 ≤ b * (L - m) := mul_nonneg hb.le (by linarith)
  have hneg : b * (al - m) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hb.le (by linarith)
  have T0 : 0 ≤ T := by simp only [T]; linarith [psiOf_ge (b * (L - m))]
  -- from a place at or after `al` to a later one the function rises at most by `T`
  have rise : ∀ y z, b * (al - m) ≤ y → y ≤ z → z ≤ b * (L - m) → psiOf z - psiOf y ≤ T := fun y z _ hyz hz => by
    rcases le_total 0 z with h0 | h0
    · have := psiOf_up (mem_Ici.mpr h0) (mem_Ici.mpr hv) hz
      have := psiOf_ge y
      simp only [T]; linarith
    · have := psiOf_nonpos (show z ≤ 1 by linarith)
      have := psiOf_ge y
      have := psiOf_up (mem_Ici.mpr le_rfl) (mem_Ici.mpr hv) hv
      have e0 : psiOf 0 = -1 := by simp [psiOf]
      have down : psiOf z ≤ psiOf y := by
        have anti : AntitoneOn psiOf (Set.Iic 0) := antitoneOn_of_deriv_nonpos (convex_Iic 0) (fun v _ => (hasDeriv_psiOf v).continuousAt.continuousWithinAt)
          (fun v _ => (hasDeriv_psiOf v).differentiableAt.differentiableWithinAt) fun v hv => by
            rw [(hasDeriv_psiOf v).deriv]; exact mul_nonpos_of_nonpos_of_nonneg (interior_subset hv) (exp_pos v).le
        exact anti (mem_Iic.mpr (hyz.trans h0)) (mem_Iic.mpr h0) hyz
      linarith
  have up : (rows.map fun row => row.n * (ageAdds m b row.last - ageAdds m b row.l)).sum ≤
      (rows.map fun row => (if row.l < row.last then row.n else 0) * T + (if row.l < row.last ∧ row.l = 0 then row.n else 0) * psiOf (b * (al - m))).sum := by
    refine List.sum_le_sum fun row hr => ?_
    obtain ⟨hn, hl, hlx, -⟩ := Row.ages (h row hr) (hf row hr)
    by_cases hs : row.l < row.last
    · obtain ⟨k1, k2, k3⟩ := hw row hr hs
      have hx : 0 < row.last := hl.trans_lt hs
      have e1 : ageAdds m b row.last = psiOf (b * (log row.last - m)) := by unfold ageAdds; rw [ite_eq_right hx.ne']
      have b1 : b * (al - m) ≤ b * (log row.last - m) := mul_le_mul_of_nonneg_left (by linarith) hb.le
      have b2 : b * (log row.last - m) ≤ b * (L - m) := mul_le_mul_of_nonneg_left (by linarith) hb.le
      rw [ite_eq_left hs, e1]
      by_cases h0 : row.l = 0
      · rw [ite_eq_left ⟨hs, h0⟩]
        have e2 : ageAdds m b row.l = 0 := by unfold ageAdds; rw [ite_eq_left h0]
        rw [e2]
        have := mul_le_mul_of_nonneg_left (rise _ _ le_rfl b1 b2) hn.le
        linarith
      · rw [ite_eq_right (fun h => h0 h.2)]
        have e2 : ageAdds m b row.l = psiOf (b * (log row.l - m)) := by unfold ageAdds; rw [ite_eq_right h0]
        rw [e2]
        have b3 : b * (al - m) ≤ b * (log row.l - m) := mul_le_mul_of_nonneg_left (by linarith [k3 h0]) hb.le
        have b4 : b * (log row.l - m) ≤ b * (log row.last - m) := mul_le_mul_of_nonneg_left (by linarith [log_le_log (lt_of_le_of_ne hl (Ne.symm h0)) hlx]) hb.le
        have := mul_le_mul_of_nonneg_left (rise _ _ b3 b4 b2) hn.le
        linarith
    · rw [ite_eq_right hs, ite_eq_right (fun h => hs h.1), row_zero h hf hr hs]; simp
  refine up.trans ?_
  rw [List.sum_map_add, List.sum_map_mul_right, List.sum_map_mul_right]
  change unitsOf rows * T + unitsStart rows * psiOf (b * (al - m)) ≤ 0
  have N0 : 0 ≤ unitsOf rows := List.sum_nonneg fun y hy => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    split_ifs; exacts [(h row hr).1.le, le_rfl]
  have S0 : 0 ≤ unitsStart rows := List.sum_nonneg fun y hy => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    split_ifs; exacts [(h row hr).1.le, le_rfl]
  have t1 := mul_le_mul_of_nonneg_left (psiOf_le hv) N0
  have t2 : psiOf (b * (al - m)) ≤ -exp (b * (al - m)) := by unfold psiOf; nlinarith [exp_pos (b * (al - m))]
  have t3 := mul_le_mul_of_nonneg_left t2 S0
  have e3 : exp (b * (L - m)) = exp (b * (L - al)) * exp (b * (al - m)) := by rw [← exp_add]; ring_nf
  have t4 := mul_le_mul_of_nonneg_right hsmall (exp_pos (b * (al - m))).le
  rw [e3] at t1
  simp only [T]
  linarith

/-- The lower end as the page has it: `min (1 / R) (sqrt (2 n0 / (e N)) / M)`. -/
theorem late_lower_end_page {a0 r : ℝ} (hbest : IsBest rows a0 r) {al L b : ℝ} (hw : Within rows al L) (hb : 0 < b) (hM : meanLogAge rows < L) (h1 : b ≤ 1 / (L - al))
    (h2 : b ≤ √(2 * unitsStart rows / (exp 1 * unitsOf rows)) / (L - meanLogAge rows)) : b ≤ r := by
  obtain ⟨m1, -⟩ := mean_within h hf hd hw
  have N0 : 0 ≤ unitsOf rows := List.sum_nonneg fun y hy => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    split_ifs; exacts [(h row hr).1.le, le_rfl]
  have S0 : 0 ≤ unitsStart rows := List.sum_nonneg fun y hy => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    split_ifs; exacts [(h row hr).1.le, le_rfl]
  refine late_lower_end_start h hf hd hbest hw hb ?_
  have hR : 0 < L - al := by linarith
  have hM' : 0 < L - meanLogAge rows := by linarith
  rw [le_div_iff₀ hR] at h1
  rw [le_div_iff₀ hM'] at h2
  have k1 := exp_le_exp.mpr h1
  have k2 := pow_le_pow_left₀ (mul_pos hb hM').le h2 2
  have p : 0 ≤ 2 * unitsStart rows / (exp 1 * unitsOf rows) := by positivity
  rw [sq_sqrt p] at k2
  have k3 := mul_le_mul k2 k1 (exp_pos _).le p
  have k4 := mul_le_mul_of_nonneg_left k3 N0
  refine k4.trans ?_
  rcases N0.eq_or_lt with e | N0
  · rw [← e]; simp; exact S0
  · refine le_of_eq ?_
    have := exp_pos (1:ℝ)
    field_simp

/-- **Lemma 2, the lower end with all units late**: `4 |F 0| / R ^ 2`. -/
theorem late_lower_end_late {a0 r : ℝ} (hbest : IsBest rows a0 r) (hlate : AllLate rows) {al M : ℝ} (hw : Within rows al M) : 4 * |lateF rows 0| / (M - al) ^ 2 ≤ r := by
  obtain ⟨hr0, hr⟩ := (late_shape_iff h hf hd r).mp ⟨a0, hbest⟩
  obtain ⟨fin, below, above⟩ := late_finite h hf hw hlate
  have k := (bounded_root_place aemeasurable_id' below above (watch_not_const h hf hd) (r := r) (g := meanLogAge rows) (by unfold lateF at hr; linarith)).2.2
  rwa [abs_of_pos hr0] at k

end Rows

end Surpyval

#print axioms Surpyval.late_upper_end
#print axioms Surpyval.late_lower_end_start
#print axioms Surpyval.late_lower_end_page
#print axioms Surpyval.late_lower_end_late
