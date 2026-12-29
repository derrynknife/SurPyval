import SurpyvalProofs.DirectCostModel
import SurpyvalProofs.DirectCostLate

/-!
# What one look costs with late entry

"Each look costs a number of operations in proportion to `n`", of Theorem 3 of `docs/proofs/direct_method_its_cost.rst`: one look as a program, which gives `F(b)` and its slope from one pass over the
rows, with two exponentials for each; and that these are the `lateF` and `tiltVar` of `LateLook.lean`, which are integrals over the time under watch.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.DirectCost

/-! ## The three integrals of a row -/

/-- `t ^ k exp (b t)` integrated: a function with that slope. -/
noncomputable def prim0 (b t : ℝ) : ℝ := exp (b * t) / b
noncomputable def prim1 (b t : ℝ) : ℝ := exp (b * t) * (t / b - 1 / b ^ 2)
noncomputable def prim2 (b t : ℝ) : ℝ := exp (b * t) * (t ^ 2 / b - 2 * t / b ^ 2 + 2 / b ^ 3)

noncomputable def prim : ℕ → ℝ → ℝ → ℝ
  | 0 => prim0
  | 1 => prim1
  | _ => prim2

lemma hasDeriv_prim {b : ℝ} (hb : b ≠ 0) (k : ℕ) (hk : k ≤ 2) (t : ℝ) : HasDerivAt (prim k b) (t ^ k * exp (b * t)) t := by
  have e : HasDerivAt (fun t => exp (b * t)) (exp (b * t) * b) t := ((hasDerivAt_id t).const_mul b).exp.congr_deriv (by simp)
  interval_cases k
  · exact (e.div_const b).congr_deriv (by field_simp)
  · exact (e.mul (((hasDerivAt_id t).div_const b).sub_const (1 / b ^ 2))).congr_deriv (by simp only [id]; field_simp; ring)
  · have p : HasDerivAt (fun t : ℝ => t ^ 2 / b - 2 * t / b ^ 2 + 2 / b ^ 3) (2 * t / b - 2 / b ^ 2) t :=
      ((((hasDerivAt_pow 2 t).div_const b).sub (((hasDerivAt_id t).const_mul 2).div_const (b ^ 2))).add_const _).congr_deriv (by norm_num)
    exact (e.mul p).congr_deriv (by field_simp; ring)

/-- It goes to 0 far on the left, for `b > 0`. -/
lemma prim_left {b : ℝ} (hb : 0 < b) (k : ℕ) (hk : k ≤ 2) : Tendsto (prim k b) atBot (𝓝 0) := by
  have key : ∀ j : ℕ, Tendsto (fun t : ℝ => t ^ j * exp (b * t)) atBot (𝓝 0) := fun j => by
    have h1 := (tendsto_pow_mul_exp_neg_atTop_nhds_zero j).comp (tendsto_neg_atBot_atTop.const_mul_atTop hb)
    have h2 := h1.const_mul ((-1 / b) ^ j)
    rw [mul_zero] at h2
    refine h2.congr fun t => ?_
    simp only [Function.comp]
    rw [← mul_assoc, ← mul_pow, show -1 / b * (b * -t) = t by field_simp, show -(b * -t) = b * t by ring]
  have k0 := key 0
  have k1 := key 1
  have k2 := key 2
  simp only [pow_zero, one_mul, pow_one] at k0 k1
  interval_cases k
  · have := k0.div_const b; rw [zero_div] at this; exact this
  · have := (k1.div_const b).sub (k0.div_const (b ^ 2)); rw [zero_div, zero_div, sub_zero] at this
    exact this.congr fun t => by simp only [prim, prim1]; ring
  · have := ((k2.div_const b).sub (k1.const_mul (2 / b ^ 2))).add (k0.const_mul (2 / b ^ 3)); simp only [zero_div, mul_zero, sub_zero, add_zero] at this
    exact this.congr fun t => by simp only [prim, prim2]; ring

/-- What an age adds: 0 for the age 0. -/
noncomputable def endOf (k : ℕ) (b x : ℝ) : ℝ := if x = 0 then 0 else prim k b (log x)

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)

/-- The integral over the time that one unit was under watch. -/
lemma stretch_integral {row : Row} (hl : row.Legal) (hfo : row.Followed) {b : ℝ} (hb : b ≠ 0) (hside : 0 < b ∨ (row.l < row.last → row.l ≠ 0)) {k : ℕ} (hk : k ≤ 2)
    (hi : IntegrableOn (fun t : ℝ => t ^ k * exp (b * t)) row.stretch) :
    ∫ t in row.stretch, t ^ k * exp (b * t) = endOf k b row.last - endOf k b row.l := by
  obtain ⟨-, h0, hlx, -⟩ := Row.ages hl hfo
  unfold Row.stretch at hi ⊢
  split_ifs at hi ⊢ with h1 h2
  · have hx : 0 < row.last := h0.trans_lt h1
    have pb : 0 < b := hside.resolve_right fun H => H h1 h2
    rw [endOf, endOf, ite_eq_right hx.ne', ite_eq_left h2, sub_zero, ← integral_Iic_eq_integral_Iio]
    have := integral_Iic_of_hasDerivAt_of_tendsto (a := log row.last) (hasDeriv_prim hb k hk _).continuousAt.continuousWithinAt (fun t _ => hasDeriv_prim hb k hk t)
      ((integrableOn_Iic_iff_integrableOn_Iio).mpr hi) (prim_left pb k hk)
    rw [this, sub_zero]
  · have hl0 : 0 < row.l := lt_of_le_of_ne h0 (Ne.symm h2)
    have hx : 0 < row.last := hl0.trans h1
    rw [endOf, endOf, ite_eq_right hx.ne', ite_eq_right h2, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le (log_le_log hl0 h1.le)]
    exact intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hasDeriv_prim hb k hk t) (by apply Continuous.intervalIntegrable; fun_prop)
  · have : row.l = row.last := le_antisymm hlx (not_lt.mp h1)
    simp [this]

include h hf in
/-- `∫ t ^ k exp (b t)` over the time under watch, as a sum over the rows. -/
lemma watch_sum {b : ℝ} (hb : b ≠ 0) (hside : 0 < b ∨ AllLate rows) {k : ℕ} (hk : k ≤ 2) (hi : Integrable (fun t : ℝ => t ^ k * exp (b * t)) (watchMeasure rows)) :
    tiltInt (watchMeasure rows) (fun x => x) k b = (rows.map fun row => row.n * (endOf k b row.last - endOf k b row.l)).sum := by
  have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → Integrable (fun t : ℝ => t ^ k * exp (b * t)) (watchMeasure l) →
      ∫ t, t ^ k * exp (b * t) ∂watchMeasure l = (l.map fun row => row.n * (endOf k b row.last - endOf k b row.l)).sum := by
    intro l
    induction l with
    | nil => intro _ _; simp [watchMeasure]
    | cons row l ih =>
      intro hl hil
      have hr := hl row List.mem_cons_self
      have hn : 0 < row.n := (h row hr).1
      rw [watch_cons] at hil ⊢
      obtain ⟨i1, i2⟩ := integrable_add_measure.mp hil
      have i1' : IntegrableOn (fun t : ℝ => t ^ k * exp (b * t)) row.stretch :=
        (integrable_smul_measure (ENNReal.ofReal_pos.mpr hn).ne' ENNReal.ofReal_ne_top).mp i1
      rw [integral_add_measure i1 i2, ih (fun r hr => hl r (List.mem_cons_of_mem _ hr)) i2, integral_smul_measure, ENNReal.toReal_ofReal hn.le,
        stretch_integral (h row hr) (hf row hr) hb (hside.imp_right fun late hlt => (late row hr ((Row.ages (h row hr) (hf row hr)).2.2.2.1.mpr hlt)).ne') hk i1',
        List.map_cons, List.sum_cons, smul_eq_mul]
  exact key rows (fun _ h => h) hi

/-! ## The program -/

/-- A row as the program has it: the logs of the age of entry and of the end, the count, and whether it was watched from the start (then the first number is not used). They are worked out once, before the first look. -/
structure LateRow where
  lam : ℝ
  last : ℝ
  n : ℝ
  fromStart : Bool

/-- What an end adds to the three sums. -/
noncomputable def endPaid (b t : ℝ) : Paid (ℝ × ℝ × ℝ) := do
  let e ← expOf (← times b t)
  let z ← divide e b
  let y ← minus t (← divide 1 b)
  let one ← times z y
  let two ← times z (← plus (← times y y) (← divide 1 (← times b b)))
  pure (z, one, two)

/-- What a row adds: each sum is the count times the difference of its two ends. -/
noncomputable def rowPaid (b : ℝ) (r : LateRow) : Paid (ℝ × ℝ × ℝ) := do
  let p ← endPaid b r.last
  let q ← if r.fromStart then one (0, 0, 0) else (do let _ ← one (); endPaid b r.lam)
  let z ← times r.n (← minus p.1 q.1)
  let o ← times r.n (← minus p.2.1 q.2.1)
  let t ← times r.n (← minus p.2.2 q.2.2)
  pure (z, o, t)

/-- **One look with late entry**: `F(b)` and its slope. `mean` is the failures' mean log age, known before. -/
noncomputable def lateLook {m : ℕ} (rs : Fin m → LateRow) (mean b : ℝ) : Paid (ℝ × ℝ) := asLook do
  let w ← keep fun i => rowPaid b (rs i)
  let s0 ← addUp m fun i => pure (w i).1
  let s1 ← addUp m fun i => pure (w i).2.1
  let s2 ← addUp m fun i => pure (w i).2.2
  let mu ← divide s1 s0
  let F ← minus mu mean
  let F1 ← minus (← divide s2 s0) (← times mu mu)
  pure (F, F1)

/-- And `q`, `R` the length of the range: `k = R + 6 / b` with units watched from the start, `k = R` if all entered late. -/
noncomputable def lateSize (some : Bool) (R b : ℝ) (F : ℝ × ℝ) : Paid ℝ := do
  let k ← if some then (do plus R (← divide 6 b)) else (do let _ ← one (); one R)
  let size ← larger F.1 (← minus 0 F.1)
  divide (← times k size) F.2

lemma lateSize_spec (some : Bool) (R b : ℝ) (F : ℝ × ℝ) : (lateSize some R b F).val = (if some then R + 6 / b else R) * |F.1| / F.2 ∧ (lateSize some R b F).ops = 7 ∧
    (lateSize some R b F).looks = 0 := by
  cases some <;> simp [lateSize, times, divide, plus, minus, larger, atMost, choose, abs_eq_max_neg] <;> (split_ifs <;> simp [max_def, *])

lemma endPaid_spec (b t : ℝ) : (endPaid b t).val = (prim 0 b t, prim 1 b t, prim 2 b t) ∧ (endPaid b t).ops = 11 ∧ (endPaid b t).looks = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [endPaid, Paid.bind_val, Paid.pure_val, expOf, times, divide, minus, plus, one_val, prim, prim0, prim1, prim2, Prod.mk.injEq, true_and]
    constructor
    · by_cases hb : b = 0
      · subst hb; simp
      · field_simp
    · by_cases hb : b = 0
      · subst hb; simp
      · field_simp; ring
  · simp [endPaid, expOf, times, divide, minus, plus]
  · simp [endPaid, expOf, times, divide, minus, plus]

lemma rowPaid_price (b : ℝ) (r : LateRow) : (rowPaid b r).ops ≤ 29 ∧ (rowPaid b r).looks = 0 := by
  obtain ⟨lam, last, n, st⟩ := r
  cases st <;> simp [rowPaid, (endPaid_spec b _).2.1, (endPaid_spec b _).2.2, times, minus]

/-- The price of a look: at most `32 n + 5`. -/
theorem lateLook_price {m : ℕ} (rs : Fin m → LateRow) (mean b : ℝ) : (lateLook rs mean b).ops ≤ 32 * m + 5 ∧ (lateLook rs mean b).looks = 1 := by
  have e : ∑ i, (rowPaid b (rs i)).ops ≤ 29 * m := by
    refine (Finset.sum_le_sum fun i _ => (rowPaid_price b (rs i)).1).trans ?_
    simp [mul_comm]
  have e' : ∑ i, (rowPaid b (rs i)).looks = 0 := Finset.sum_eq_zero fun i _ => (rowPaid_price b (rs i)).2
  constructor
  · simp [lateLook, addUp_ops, divide, minus, times]; omega
  · simp [lateLook, addUp_looks, divide, minus, times, (rowPaid_price b _).2]

/-- A row of the data as the program has it. -/
noncomputable def toLate (row : Row) : LateRow := by
  classical exact ⟨log row.l, log row.last, row.n, decide (row.l = 0)⟩

lemma rowPaid_val (b : ℝ) {row : Row} (hx : row.last ≠ 0) : (rowPaid b (toLate row)).val =
    (row.n * (endOf 0 b row.last - endOf 0 b row.l), row.n * (endOf 1 b row.last - endOf 1 b row.l), row.n * (endOf 2 b row.last - endOf 2 b row.l)) := by
  by_cases h0 : row.l = 0
  · simp [rowPaid, toLate, (endPaid_spec b _).1, times, minus, endOf, h0, hx]
  · simp [rowPaid, toLate, (endPaid_spec b _).1, times, minus, endOf, h0, hx]

include h hf in
/-- **One look with late entry gives `F(b)` and its slope**, at every shape above 0, and if all units entered late at every one but 0. (Units still running at the age 0 say nothing, and are left out beforehand: `0 < last`.) -/
theorem lateLook_val (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hx : ∀ row ∈ rows, 0 < row.last) {b : ℝ} (hb : b ≠ 0) (hside : 0 < b ∨ AllLate rows) :
    (lateLook (fun i : Fin rows.length => toLate rows[i]) (meanLogAge rows) b).val = (lateF rows b, tiltVar (watchMeasure rows) (fun x => x) b) := by
  have facts : b ∈ interior (ProbabilityTheory.integrableExpSet (fun x : ℝ => x) (watchMeasure rows)) ∧ 0 < tiltInt (watchMeasure rows) (fun x => x) 0 b := by
    rcases hside with hb | late
    · obtain ⟨f1, -, f3⟩ := watch_facts h hf hd hb; exact ⟨f1, f3⟩
    · obtain ⟨al, M, -, hw⟩ := within_exists rows
      obtain ⟨fin, below, above⟩ := late_finite h hf hw late
      have int := bounded_all (μ := watchMeasure rows) aemeasurable_id' below above b
      exact ⟨int, tiltInt_pos int (measure_ne_zero (watch_not_const h hf hd))⟩
  obtain ⟨int, pos⟩ := facts
  have S : ∀ k ≤ 2, ∑ i : Fin rows.length, rows[i].n * (endOf k b rows[i].last - endOf k b rows[i].l) = tiltInt (watchMeasure rows) (fun x => x) k b := fun k hk => by
    rw [watch_sum h hf hb hside hk (integrable_pow int k), ← List.sum_ofFn]
    congr 1
    exact List.ext_getElem (by simp) (by simp)
  have ev : ∀ i : Fin rows.length, (rowPaid b (toLate rows[i])).val = (rows[i].n * (endOf 0 b rows[i].last - endOf 0 b rows[i].l),
      rows[i].n * (endOf 1 b rows[i].last - endOf 1 b rows[i].l), rows[i].n * (endOf 2 b rows[i].last - endOf 2 b rows[i].l)) := fun i =>
    rowPaid_val b (hx _ (List.getElem_mem _)).ne'
  simp only [lateLook, asLook_val, Paid.bind_val, keep_val, addUp_val, divide, minus, times, one_val, Paid.pure_val, ev]
  rw [S 0 (by norm_num), S 1 (by norm_num), S 2 le_rfl]
  rw [tiltVar_eq int pos]; unfold lateF tiltMean
  rw [sq]

/-! ## The look at 0, for the lower end if all units entered late -/

/-- `F(0)`: the plain mean of the log age under watch, less the failures' mean. One pass, without exponentials. -/
noncomputable def zeroLook {m : ℕ} (rs : Fin m → LateRow) (mean : ℝ) : Paid ℝ := asLook do
  let w ← keep fun i => do times (rs i).n (← minus (rs i).last (rs i).lam)
  let s0 ← addUp m fun i => pure (w i)
  let s1 ← addUp m fun i => do times (w i) (← divide (← plus (rs i).last (rs i).lam) 2)
  minus (← divide s1 s0) mean

theorem zeroLook_price {m : ℕ} (rs : Fin m → LateRow) (mean : ℝ) : (zeroLook rs mean).ops = 7 * m + 2 ∧ (zeroLook rs mean).looks = 1 := by
  constructor
  · simp [zeroLook, addUp_ops, divide, minus, times, plus]; ring
  · simp [zeroLook, addUp_looks, divide, minus, times, plus]

include h hf in
theorem zeroLook_val (hlate : AllLate rows) :
    (zeroLook (fun i : Fin rows.length => toLate rows[i]) (meanLogAge rows)).val = lateF rows 0 := by
  obtain ⟨al, M, -, hw⟩ := within_exists rows
  obtain ⟨fin, below, above⟩ := late_finite h hf hw hlate
  have int := bounded_all (μ := watchMeasure rows) aemeasurable_id' below above 0
  have one_row : ∀ row ∈ rows, ∀ k : ℕ, ∫ t in row.stretch, t ^ k * exp (0 * t) = (log row.last ^ (k + 1) - log row.l ^ (k + 1)) / (k + 1) := fun row hr k => by
    obtain ⟨-, h0, hlx, hs, -⟩ := Row.ages (h row hr) (hf row hr)
    simp only [zero_mul, exp_zero, mul_one]
    unfold Row.stretch
    split_ifs with h1 h2
    · exact absurd h2 (hlate row hr (hs.mpr h1)).ne'
    · have hl0 : 0 < row.l := lt_of_le_of_ne h0 (Ne.symm h2)
      rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le (log_le_log hl0 h1.le), integral_pow]
    · have : row.l = row.last := le_antisymm hlx (not_lt.mp h1)
      simp [this]
  have S : ∀ k : ℕ, tiltInt (watchMeasure rows) (fun x => x) k 0 = ∑ i : Fin rows.length, rows[i].n * ((log rows[i].last ^ (k + 1) - log rows[i].l ^ (k + 1)) / (k + 1)) := fun k => by
    have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → Integrable (fun t : ℝ => t ^ k * exp (0 * t)) (watchMeasure l) →
        ∫ t, t ^ k * exp (0 * t) ∂watchMeasure l = (l.map fun row => row.n * ((log row.last ^ (k + 1) - log row.l ^ (k + 1)) / (k + 1))).sum := by
      intro l
      induction l with
      | nil => intro _ _; simp [watchMeasure]
      | cons row l ih =>
        intro hl hil
        have hr := hl row List.mem_cons_self
        have hn : 0 < row.n := (h row hr).1
        rw [watch_cons] at hil ⊢
        obtain ⟨i1, i2⟩ := integrable_add_measure.mp hil
        rw [integral_add_measure i1 i2, ih (fun r hr => hl r (List.mem_cons_of_mem _ hr)) i2, integral_smul_measure, ENNReal.toReal_ofReal hn.le, one_row row hr k,
          List.map_cons, List.sum_cons, smul_eq_mul]
    have := key rows (fun _ h => h) (integrable_pow int k)
    unfold tiltInt
    rw [this, ← List.sum_ofFn]
    congr 1
    exact List.ext_getElem (by simp) (by simp)
  have e0 := S 0
  have e1 := S 1
  simp only [zeroLook, asLook_val, Paid.bind_val, keep_val, addUp_val, divide, minus, times, plus, one_val, Paid.pure_val, toLate]
  unfold lateF tiltMean
  rw [e0, e1]
  congr 2
  · exact Finset.sum_congr rfl fun i _ => by push_cast; ring
  · exact Finset.sum_congr rfl fun i _ => by push_cast; ring

end Surpyval.DirectCost

#print axioms Surpyval.DirectCost.lateLook_price
#print axioms Surpyval.DirectCost.lateLook_val
#print axioms Surpyval.DirectCost.zeroLook_val
