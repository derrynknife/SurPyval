import SurpyvalProofs.LargerFamiliesNoneOf

/-!
The last step of Theorems 7 and 12 of larger_families.rst: the best rate of the power law that stops at the last failure is known to lie in a short stretch. The
number `k₀` worked out at the lower end of the stretch, less one part in a hundred, will do for it.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesNone Surpyval.LargerFamiliesNoneOf

namespace Surpyval.LargerFamiliesNoneRate

variable {rows : List Row} {m r r₁ r₂ lam g b M k : ℝ}

/-! ## The rows as the rate moves -/

/-- `t` falls as the rate rises, and in a stretch of the ratio `1 + δ` by no more than `δ (1 + t)`. -/
lemma tee_moves {c δ : ℝ} (hc : c < 0) (h1 : 0 < r₁) (h12 : r₁ ≤ r) (hr : r ≤ r₁ * (1 + δ)) (hδ : 0 ≤ δ) :
    tee (r * c) ≤ tee (r₁ * c) ∧ tee (r₁ * c) - tee (r * c) ≤ δ * (1 + tee (r₁ * c)) := by
  have mono : ∀ {x y : ℝ}, x ≤ y → y < 0 → tee x ≤ tee y := fun {x y} hxy hy => by
    have a := exp_le_exp.2 hxy
    have b := exp_lt_one_iff.2 hy
    exact div_le_div₀ (exp_pos y).le a (by linarith) (by linarith)
  have n1 : r₁ * c < 0 := mul_neg_of_pos_of_neg h1 hc
  refine ⟨mono (by nlinarith) n1, ?_⟩
  have low : tee (r₁ * (1 + δ) * c) ≤ tee (r * c) := mono (by nlinarith) (mul_neg_of_pos_of_neg (h1.trans_le h12) hc)
  suffices tee (r₁ * c) - tee (r₁ * (1 + δ) * c) ≤ δ * (1 + tee (r₁ * c)) by linarith
  set v := r₁ * c with hv
  have e : r₁ * (1 + δ) * c = v + v * δ := by rw [hv]; ring
  rw [e]
  have a1 : exp v < 1 := exp_lt_one_iff.2 n1
  have a2 : exp (v + v * δ) < 1 := exp_lt_one_iff.2 (by nlinarith)
  have p1 := exp_pos v
  have p2 := exp_pos (v * δ)
  -- between 0 and `-(v + v δ)` the exponential is below the chord
  have conv := convexOn_exp.2 (mem_univ (-(v + v * δ))) (mem_univ 0) (show 0 ≤ δ / (1 + δ) by positivity) (show 0 ≤ 1 / (1 + δ) by positivity)
    (by field_simp; ring)
  have e2 : δ / (1 + δ) * -(v + v * δ) + 1 / (1 + δ) * 0 = -(v * δ) := by field_simp; ring
  simp only [smul_eq_mul] at conv
  rw [e2, exp_zero] at conv
  have conv2 : (1 + δ) * exp v ≤ δ + exp (v + v * δ) := by
    have h := mul_le_mul_of_nonneg_left conv (show 0 ≤ (1 + δ) * exp (v + v * δ) by positivity)
    have x1 : exp (v + v * δ) * exp (-(v * δ)) = exp v := by rw [← exp_add]; congr 1; ring
    have x2 : exp (v + v * δ) * exp (-(v + v * δ)) = 1 := by rw [← exp_add]; simp
    have l1 : (1 + δ) * exp (v + v * δ) * exp (-(v * δ)) = (1 + δ) * exp v := by rw [mul_assoc, x1]
    have l2 : (1 + δ) * exp (v + v * δ) * (δ / (1 + δ) * exp (-(v + v * δ)) + 1 / (1 + δ) * 1) =
        δ * (exp (v + v * δ) * exp (-(v + v * δ))) + exp (v + v * δ) := by field_simp
    rw [l1, l2, x2] at h; linarith
  rw [exp_add] at conv2 a2
  simp only [tee]
  rw [exp_add]
  have d1 : 0 < 1 - exp v := by linarith
  have d2 : 0 < 1 - exp v * exp (v * δ) := by linarith
  have e3 : exp v / (1 - exp v) - exp v * exp (v * δ) / (1 - exp v * exp (v * δ)) =
      exp v * (1 - exp (v * δ)) / ((1 - exp v) * (1 - exp v * exp (v * δ))) := by field_simp; ring
  have e4 : δ * (1 + exp v / (1 - exp v)) = δ * (1 - exp v * exp (v * δ)) / ((1 - exp v) * (1 - exp v * exp (v * δ))) := by
    have : 1 + exp v / (1 - exp v) = 1 / (1 - exp v) := by field_simp; ring
    rw [this, mul_div_mul_right _ _ d2.ne', mul_one_div]
  rw [e3, e4]
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  have w1 : exp (v * δ) ≤ 1 := exp_le_one_iff.2 (by nlinarith)
  have x1 : exp v * exp (v * δ) ≤ exp v := mul_le_of_le_one_right p1.le w1
  nlinarith

open Classical in
/-- What a row has in `A = n_T (1 - lam)`: 1 for a failure and for a unit found failed before `m`, `-t` for a range that `m` is in. -/
noncomputable def rowA (m r : ℝ) (known : Known) : ℝ := slopeSum m r 0 known + if known = .failedAt m then 1 else 0

open Classical in
/-- 1 for each row, but 0 for a unit found failed at `m` or after it. -/
noncomputable def rowU (m : ℝ) : Known → ℝ
  | .failedBy y => if y < m then 1 else 0
  | _ => 1

/-- `A`. -/
noncomputable def bigA (rows : List Row) (m r : ℝ) : ℝ := (rows.map fun row => row.n * rowA m r row.known).sum

/-- The units that count. -/
noncomputable def units (rows : List Row) (m : ℝ) : ℝ := (rows.map fun row => row.n * rowU m row.known).sum

/-- The slope of the log-likelihood in the rate. -/
noncomputable def rateSlope (rows : List Row) (m r : ℝ) : ℝ := fails rows / r + (rows.map fun row => row.n * slopeAges m r row.known).sum

lemma row_moves {δ : ℝ} (h1 : 0 < r₁) (h12 : r₁ ≤ r) (hr : r ≤ r₁ * (1 + δ)) (hδ : 0 ≤ δ) {row : Row} (h : row.Legal) (hf : Fits m row.known) :
    rowT m r row.known ≤ rowT m r₁ row.known ∧ rowA m r₁ row.known ≤ rowA m r row.known ∧
      rowA m r row.known - rowA m r₁ row.known ≤ δ * (rowU m row.known - rowA m r₁ row.known) := by
  obtain ⟨known, n⟩ := row
  cases known with
  | failedAt y =>
    refine ⟨le_rfl, le_rfl, ?_⟩
    by_cases hy : y = m
    · simp [rowA, rowU, slopeSum, hy]
    · simp [rowA, rowU, slopeSum, hy]
  | failedBy y =>
    refine ⟨le_rfl, le_rfl, ?_⟩
    by_cases hy : y < m
    · simp [rowA, rowU, slopeSum, hy]
    · simp [rowA, rowU, slopeSum, hy]
  | running y =>
    obtain ⟨a, b⟩ := tee_moves (c := y - m) (sub_neg.2 hf) h1 h12 hr hδ
    refine ⟨a, ?_, ?_⟩ <;> simp only [rowA, rowU, slopeSum, rowT, reduceCtorEq, if_false] <;> linarith
  | failedBetween l z =>
    by_cases hz : z < m
    · obtain ⟨a, b⟩ := tee_moves (c := l - z) (sub_neg.2 h.2) h1 h12 hr hδ
      refine ⟨by simp only [rowT, hz, if_true]; exact a, ?_, ?_⟩ <;> simp [rowA, rowU, slopeSum, hz]
    · obtain ⟨a, b⟩ := tee_moves (c := l - m) (sub_neg.2 hf) h1 h12 hr hδ
      refine ⟨by simp only [rowT, hz, if_false]; exact a, ?_, ?_⟩ <;> simp only [rowA, rowU, slopeSum, rowT, hz, reduceCtorEq, if_false] <;> linarith

lemma bigA_moves {δ : ℝ} (h1 : 0 < r₁) (h12 : r₁ ≤ r) (hr : r ≤ r₁ * (1 + δ)) (hδ : 0 ≤ δ) (h : ∀ row ∈ rows, row.Legal)
    (hf : ∀ row ∈ rows, Fits m row.known) : bigA rows m r₁ ≤ bigA rows m r ∧ bigA rows m r - bigA rows m r₁ ≤ δ * (units rows m - bigA rows m r₁) := by
  have row := fun row hr' => row_moves h1 h12 hr hδ (h row hr') (hf row hr')
  constructor
  · exact List.sum_le_sum fun q hq => mul_le_mul_of_nonneg_left (row q hq).2.1 (h q hq).1.le
  · have := List.sum_le_sum fun q hq => mul_le_mul_of_nonneg_left (row q hq).2.2 (h q hq).1.le
    have e : ∀ l : List Row, (l.map fun q => q.n * (rowA m r q.known - rowA m r₁ q.known)).sum = bigA l m r - bigA l m r₁ ∧
        (l.map fun q => q.n * (δ * (rowU m q.known - rowA m r₁ q.known))).sum = δ * (units l m - bigA l m r₁) := by
      intro l
      induction l with
      | nil => simp [bigA, units]
      | cons q l ih =>
        simp only [bigA, units, List.map_cons, List.sum_cons] at ih ⊢
        rw [ih.1, ih.2]; constructor <;> ring
    rwa [(e rows).1, (e rows).2] at this

lemma bigC_moves (hM : 0 ≤ M) {δ : ℝ} (h1 : 0 < r₁) (h12 : r₁ ≤ r) (hr : r ≤ r₁ * (1 + δ)) (hδ : 0 ≤ δ) (h : ∀ row ∈ rows, row.Legal)
    (hf : ∀ row ∈ rows, Fits m row.known) : bigC rows m r g M ≤ bigC rows m r₁ g M := by
  refine List.sum_le_sum fun q hq => mul_le_mul_of_nonneg_left ?_ (h q hq).1.le
  have := (row_moves h1 h12 hr hδ (h q hq) (hf q hq)).1
  obtain ⟨known, n⟩ := q
  cases known with
  | failedAt y => exact le_rfl
  | failedBy y => exact le_rfl
  | running y => exact add_le_add_right (mul_le_mul_of_nonneg_right (add_le_add_right this 1) hM) g
  | failedBetween l z => exact add_le_add_right (mul_le_mul_of_nonneg_right (add_le_add_right this 1) hM) g

lemma bigC_nonneg (hg : 0 ≤ g) (hM : 0 ≤ M) (h1 : 0 < r) (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, Fits m row.known) : 0 ≤ bigC rows m r g M := by
  refine List.sum_nonneg fun x hx => ?_
  obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hx
  refine mul_nonneg (h q hq).1.le ?_
  have := rowT_pos h1 (h q hq) (hf q hq)
  obtain ⟨known, n⟩ := q
  cases known with
  | failedAt y => exact hg
  | failedBy y => simp only; split_ifs <;> [exact hg; exact le_rfl]
  | running y => exact add_nonneg hg (mul_nonneg (add_nonneg zero_le_one this) hM)
  | failedBetween l z => exact add_nonneg hg (mul_nonneg (add_nonneg zero_le_one this) hM)

/-- The slopes add up to 0 with `n_T (1 - lam) = A`. -/
lemma slopes_sum : ∀ rows : List Row, (rows.map fun row => row.n * slopeSum m r lam row.known).sum = bigA rows m r - atLast rows m * (1 - lam)
  | [] => by simp [bigA, atLast]
  | row :: rows => by
    have ih := slopes_sum rows
    simp only [bigA, atLast, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    obtain ⟨known, n⟩ := row
    cases known with
    | failedAt y => by_cases hy : y = m <;> simp [rowA, slopeSum, hy] <;> ring
    | failedBy y => simp only [rowA, slopeSum, reduceCtorEq, if_false]; ring
    | running y => simp only [rowA, slopeSum, reduceCtorEq, if_false]; ring
    | failedBetween l z => simp only [rowA, slopeSum, reduceCtorEq, if_false]; ring

lemma tee_continuous {c : ℝ} (hc : c < 0) : ContinuousOn (fun r => tee (r * c)) (Ioi 0) := by
  intro r hr
  have h : 1 - exp (r * c) ≠ 0 := by have := exp_lt_one_iff.2 (mul_neg_of_pos_of_neg (mem_Ioi.1 hr) hc); linarith
  have n : ContinuousAt (fun r => exp (r * c)) r := by fun_prop
  exact (n.div (continuousAt_const.sub n) h).continuousWithinAt

lemma slopeAges_continuous {row : Row} (h : row.Legal) (hf : Fits m row.known) : ContinuousOn (fun r => slopeAges m r row.known) (Ioi 0) := by
  obtain ⟨known, n⟩ := row
  cases known with
  | failedAt y => exact continuousOn_const
  | failedBy y => exact continuousOn_const
  | running y => exact ((tee_continuous (sub_neg.2 hf)).mul continuousOn_const).neg
  | failedBetween l z =>
    by_cases hz : z < m
    · have t := tee_continuous (sub_neg.2 h.2)
      have := (t.mul (continuousOn_const (c := l - m))).neg.add ((continuousOn_const (c := (1 : ℝ)).add t).mul (continuousOn_const (c := z - m)))
      refine this.congr fun r _ => ?_
      simp only [slopeAges, rowT, hz, if_true]; rfl
    · have t := tee_continuous (sub_neg.2 hf)
      refine (t.mul (continuousOn_const (c := l - m))).neg.congr fun r _ => ?_
      simp only [slopeAges, rowT, hz, ite_false]; rfl

lemma rateSlope_continuous (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, Fits m row.known) : ContinuousOn (rateSlope rows m) (Ioi 0) := by
  refine (continuousOn_const.div continuousOn_id fun r hr => (ne_of_gt hr)).add ?_
  induction rows with
  | nil => simpa using continuousOn_const
  | cons row rows ih =>
    simp only [List.map_cons]
    exact (continuousOn_const.mul (slopeAges_continuous (h row (List.mem_cons_self)) (hf row (List.mem_cons_self)))).add
      (ih (fun q hq => h q (List.mem_cons_of_mem _ hq)) fun q hq => hf q (List.mem_cons_of_mem _ hq))

/-! ## The best rate, and `k₀` for it -/

/-- The last step of **Theorems 7 and 12** of larger_families.rst. Let the slope in the rate be above 0 at `r₁` and below 0 at `r₂ ≤ (1 + 10⁻⁶) r₁`, and let `A` at
`r₁` be above a thousandth of the units. Then the best rate `r` lies between, with it `lam < 1`, and every shape `k` below 0.99 of the least of 1, of
`1 / (b t)` for the rows and of `n_T / (b A) e^{1 - C / A}`, all three worked out at `r₁`, is small enough for it. (The program takes the least over both
ends, which is no more.) -/
theorem families_rate_between (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, Fits m row.known) (hlast : 0 < atLast rows m) (h1 : 0 < r₁) (h12 : r₁ < r₂)
    (h2 : r₂ ≤ r₁ * (1 + 1 / 10 ^ 6)) (s1 : 0 < rateSlope rows m r₁) (s2 : rateSlope rows m r₂ < 0) (hb : 0 < b) (hg : 0 ≤ g) (hM : 0 ≤ M)
    (hA : units rows m / 10 ^ 3 < bigA rows m r₁) (hA0 : 0 < bigA rows m r₁) :
    ∃ r ∈ Ioo r₁ r₂, ∃ lam, LastLaw rows m r lam ∧ atLast rows m * (1 - lam) = bigA rows m r ∧ ∀ k, 0 < k → k < 99 / 100 →
      (∀ row ∈ rows, b * k * rowT m r₁ row.known ≤ 99 / 100) →
      k < 99 / 100 * (atLast rows m / (b * bigA rows m r₁) * exp (1 - bigC rows m r₁ g M / bigA rows m r₁)) →
      Small rows m r lam g b M (bigC rows m r g M) k := by
  obtain ⟨r, hr, hr0⟩ := intermediate_value_Ioo' h12.le ((rateSlope_continuous h hf).mono fun x hx => h1.trans_le hx.1) ⟨s2, s1⟩
  have rp : 0 < r := h1.trans hr.1
  have hr2 : r ≤ r₁ * (1 + 1 / 10 ^ 6) := hr.2.le.trans h2
  have hδ : (0 : ℝ) ≤ 1 / 10 ^ 6 := by positivity
  obtain ⟨m1, m2⟩ := bigA_moves h1 hr.1.le hr2 hδ h hf
  have mC := bigC_moves (g := g) hM h1 hr.1.le hr2 hδ h hf
  have cp := bigC_nonneg hg hM rp h hf
  have Ap := hA0.trans_le m1
  set A := bigA rows m r
  set A₁ := bigA rows m r₁
  set C := bigC rows m r g M
  set C₁ := bigC rows m r₁ g M
  set nT := atLast rows m with hnT
  have eA : nT * (1 - (1 - A / nT)) = A := by rw [sub_sub_cancel, mul_div_cancel₀ _ hlast.ne']
  refine ⟨r, hr, 1 - A / nT, ⟨h, rp, hf, hlast, by have := div_pos Ap hlast; linarith, ?_, ?_⟩, eA, fun k k0 k1 kt kb => ⟨k0, by linarith, ?_, le_rfl, ?_⟩⟩
  · rw [slopes_sum, ← hnT, eA]; exact sub_self _
  · have : fails rows / r + (rows.map fun row => row.n * slopeAges m r row.known).sum = 0 := hr0
    have e := congrArg (r * ·) this
    simp only [mul_add, mul_zero, mul_div_cancel₀ _ rp.ne'] at e
    linarith
  · intro row hrow
    have := mul_le_mul_of_nonneg_left (row_moves h1 hr.1.le hr2 hδ (h row hrow) (hf row hrow)).1 (mul_pos hb k0).le
    linarith [kt row hrow]
  · rw [← hnT, eA]
    refine kb.trans_le ?_
    have q1 : C / A ≤ C₁ / A₁ := div_le_div₀ (cp.trans mC) mC hA0 m1
    have q2 : exp (1 - C₁ / A₁) ≤ exp (1 - C / A) := exp_le_exp.2 (by linarith)
    have q3 : 99 / 100 * (nT / (b * A₁)) ≤ nT / (b * A) := by
      rw [← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
      have : 99 / 100 * A ≤ A₁ := by linarith
      have := mul_le_mul_of_nonneg_left this (mul_pos hlast hb).le
      linarith
    calc 99 / 100 * (nT / (b * A₁) * exp (1 - C₁ / A₁)) = 99 / 100 * (nT / (b * A₁)) * exp (1 - C₁ / A₁) := by ring
      _ ≤ nT / (b * A) * exp (1 - C / A) := mul_le_mul q3 q2 (exp_pos _).le (by positivity)

end Surpyval.LargerFamiliesNoneRate

#print axioms Surpyval.LargerFamiliesNoneRate.families_rate_between
